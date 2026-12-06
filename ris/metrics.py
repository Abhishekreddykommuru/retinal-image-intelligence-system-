import numpy as np
from sklearn.metrics import f1_score


def confusion(y_true, y_pred, k: int = 5) -> np.ndarray:
    m = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def quadratic_weighted_kappa(y_true, y_pred, k: int = 5) -> float:
    """Agreement between two gradings, penalising a disagreement by the square of
    its distance (predicting 4 for a true 0 costs 16x more than predicting 1)."""
    o = confusion(y_true, y_pred, k).astype(np.float64)
    n = o.sum()
    if n == 0:
        return 0.0
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / n
    denom = (w * e).sum()
    return float(1 - (w * o).sum() / denom) if denom else 1.0


def grading_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred)
    per_class_recall = [float(cm[c, c] / cm[c].sum()) if cm[c].sum() else None for c in range(5)]
    ref_t, ref_p = y_true >= 2, y_pred >= 2          # "referable" DR: moderate or worse
    tp, tn = int((ref_t & ref_p).sum()), int((~ref_t & ~ref_p).sum())
    fp, fn = int((~ref_t & ref_p).sum()), int((ref_t & ~ref_p).sum())
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(5)), zero_division=0)),
        "within_one_grade": float((np.abs(y_true - y_pred) <= 1).mean()),
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm.tolist(),
        "referable_dr": {"sensitivity": tp / (tp + fn) if tp + fn else None,
                         "specificity": tn / (tn + fp) if tn + fp else None},
    }


class SegAccumulator:
    """Accumulates pixel statistics over a whole test set for one lesion type:
    Dice / IoU at a threshold, and the area under the precision-recall curve
    (AUPR, the official IDRiD segmentation metric) from 1000-bin histograms,
    so millions of pixels never have to be held in memory."""

    def __init__(self, bins: int = 1000):
        self.bins = bins
        self.pos = np.zeros(bins, dtype=np.int64)
        self.neg = np.zeros(bins, dtype=np.int64)

    def update(self, prob: np.ndarray, gt: np.ndarray):
        idx = np.clip((prob.ravel() * self.bins).astype(np.int64), 0, self.bins - 1)
        g = gt.ravel().astype(bool)
        self.pos += np.bincount(idx[g], minlength=self.bins)
        self.neg += np.bincount(idx[~g], minlength=self.bins)

    def at_threshold(self, t: float) -> dict:
        b = int(round(t * self.bins))
        tp, fn = self.pos[b:].sum(), self.pos[:b].sum()
        fp = self.neg[b:].sum()
        return {"threshold": t,
                "dice": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 1.0,
                "iou": float(tp / (tp + fp + fn)) if tp + fp + fn else 1.0,
                "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                "recall": float(tp / (tp + fn)) if tp + fn else 0.0}

    def aupr(self) -> float:
        tp = np.cumsum(self.pos[::-1])            # thresholds from high to low
        fp = np.cumsum(self.neg[::-1])
        total = self.pos.sum()
        if total == 0:
            return float("nan")
        recall = tp / total
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
        r_prev = np.concatenate([[0.0], recall[:-1]])
        return float(np.sum((recall - r_prev) * precision))

    def best_threshold(self, grid=np.arange(0.05, 0.96, 0.05)) -> float:
        return float(max(grid, key=lambda t: self.at_threshold(float(t))["dice"]))
