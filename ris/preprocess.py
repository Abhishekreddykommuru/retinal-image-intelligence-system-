"""Fundus photograph preprocessing.

* field-of-view (FOV) mask: the retina is a bright disc on a black background;
  everything outside it is ignored.
* crop to the FOV so the model's pixels are spent on the retina.
* CLAHE on the lightness channel: boosts local contrast so small, faint lesions
  (microaneurysms) stand out, without shifting colours.
"""
import cv2
import numpy as np


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str, shape) -> np.ndarray:
    if not path:
        return np.zeros(shape, dtype=bool)
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m.max(axis=2)
    if m.shape != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 0


def fov_mask(rgb: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Largest bright connected region with holes filled."""
    bright = (rgb.max(axis=2) > thresh).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n <= 1:
        return np.ones(rgb.shape[:2], dtype=bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == biggest).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def fov_bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def clahe_rgb(rgb: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def letterbox(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize keeping aspect ratio, pad to a square with black."""
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    out = np.zeros((size, size, 3), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def prepare_grading_image(path: str, size: int, clahe: bool) -> np.ndarray:
    rgb = read_rgb(path)
    y0, y1, x0, x1 = fov_bbox(fov_mask(rgb))
    rgb = rgb[y0:y1, x0:x1]
    if clahe:
        rgb = clahe_rgb(rgb)
    return letterbox(rgb, size)
