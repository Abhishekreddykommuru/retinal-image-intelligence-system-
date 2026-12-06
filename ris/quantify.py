"""Turn lesion masks into measurements.

Connected-component analysis groups touching lesion pixels into individual lesions.
For each lesion type we report count, total and mean area (pixels) and the share of
the retina it covers. Pixel areas are not physical areas (that needs camera calibration).
"""
import cv2
import numpy as np

from .idrid import LESIONS

MIN_AREA = {"MA": 3, "HE": 10, "EX": 5, "SE": 20}     # drop specks smaller than this (pixels)


def components(mask: np.ndarray, min_area: int = 1):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return labels, keep, stats, cents


def quantify(masks: np.ndarray, fov: np.ndarray) -> dict:
    """masks: (4, H, W) bool. Returns per-lesion-type measurements."""
    retina = max(int(fov.sum()), 1)
    out = {}
    for i, k in enumerate(LESIONS):
        _, keep, stats, _ = components(masks[i] & fov, MIN_AREA[k])
        areas = stats[keep, cv2.CC_STAT_AREA] if keep else np.array([], dtype=np.int64)
        out[k] = {"count": int(len(keep)), "total_area_px": int(areas.sum()),
                  "mean_area_px": float(areas.mean()) if len(areas) else 0.0,
                  "retina_share_pct": float(100.0 * areas.sum() / retina)}
    return out


def lesion_detection(pred: np.ndarray, gt: np.ndarray, min_area: int = 1, tol: int = 2) -> dict:
    """Lesion-level matching for one lesion type in one image.
    A ground-truth lesion is found if a predicted lesion overlaps it (within `tol` px);
    a predicted lesion is correct if it overlaps some ground-truth lesion."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gl, gkeep, _, _ = components(gt, 1)
    pl, pkeep, _, _ = components(pred, min_area)
    pred_d = cv2.dilate(pred.astype(np.uint8), k).astype(bool)
    gt_d = cv2.dilate(gt.astype(np.uint8), k).astype(bool)
    found = len(set(np.unique(gl[pred_d]).tolist()) & set(gkeep))
    correct = len(set(np.unique(pl[gt_d]).tolist()) & set(pkeep))
    return {"gt_lesions": len(gkeep), "found": found, "pred_lesions": len(pkeep), "correct": correct}


COLORS = {"MA": (255, 0, 0), "HE": (255, 255, 0), "EX": (0, 255, 255), "SE": (255, 0, 255)}


def overlay(rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray = None, scale: float = 0.25) -> np.ndarray:
    """Downscaled photo with predicted lesion outlines (colour per type); ground truth,
    if given, is shown side by side."""
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def draw(masks):
        img = small.copy()
        for i, k in enumerate(LESIONS):
            r = max(1, int(round(1 / scale)))           # grow tiny lesions so they survive downscaling
            m = cv2.dilate(masks[i].astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            m = cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, COLORS[k], 1)
        return img

    panels = [draw(pred)] + ([draw(gt)] if gt is not None else [])
    return np.concatenate(panels, axis=1)
