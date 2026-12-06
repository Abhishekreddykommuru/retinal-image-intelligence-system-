"""Lesion segmentation (MA, HE, EX, SE) on IDRiD, then lesion-level detection and
quantification on the official 27-image test set.

    python scripts/train_segmentation.py --data-root /kaggle/input --epochs 40

Steps
  1. load the 54 training photos at full resolution; hold out --val-count for validation
  2. train a ResNet-34 U-Net on lesion-centred 512x512 crops (BCE + Dice loss)
  3. every --val-every epochs, predict the validation photos at full resolution
     (sliding window) and keep the model with the best mean AUPR
  4. pick one threshold per lesion type on validation (best Dice)
  5. test: AUPR, Dice, IoU per lesion type, lesion-level sensitivity/precision,
     per-image lesion counts/areas (predicted vs ground truth), overlay images

Writes checkpoints/seg_<run>.pt, results/segmentation_<run>.json,
results/lesion_report_<run>.csv, results/overlays_<run>/*.png
"""
import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ris.idrid import LESIONS, describe, index_idrid  # noqa: E402
from ris.metrics import SegAccumulator  # noqa: E402
from ris.models import UNetResNet34, count_parameters  # noqa: E402
from ris.quantify import MIN_AREA, lesion_detection, overlay, quantify  # noqa: E402
from ris.segment import CropDataset, SegImage, sliding_window  # noqa: E402
from ris.utils import get_device, save_json, seed_everything  # noqa: E402


class BCEDiceLoss(nn.Module):
    """BCE scores every pixel; soft Dice scores overlap per lesion type, so the rare
    lesion pixels (often <0.1% of a crop) are not drowned out by background."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        inter = (p * target).sum((0, 2, 3))
        dice = (2 * inter + self.smooth) / (p.sum((0, 2, 3)) + target.sum((0, 2, 3)) + self.smooth)
        return self.bce(logits, target) + (1 - dice).mean()


def predict_set(model, images, device, a):
    accs = [SegAccumulator() for _ in LESIONS]
    preds = []
    for im in images:
        prob = sliding_window(model, im.rgb, device, tile=a.crop, overlap=a.overlap, batch=a.infer_batch,
                              amp=not a.no_amp, flip_tta=a.tta)
        gt = im.masks()
        for c in range(len(LESIONS)):
            accs[c].update(prob[c], gt[c])
        preds.append(prob)
    return accs, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = full 4288x2848 resolution")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--crops-per-epoch", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--infer-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-count", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--tta", action="store_true", help="horizontal-flip test-time augmentation")
    ap.add_argument("--overlays", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()

    seed_everything(a.seed)
    device = get_device()
    run = a.run_name or f"unet_r34{'_clahe' if a.clahe else ''}{'' if a.scale == 1.0 else f'_s{a.scale}'}"
    idx = index_idrid(a.data_root)
    print(describe(idx))
    train_rows, test_rows = idx["segmentation"]["train"], idx["segmentation"]["test"]
    if not train_rows or not test_rows:
        raise SystemExit("IDRiD segmentation images not found under --data-root")

    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(train_rows))
    val_rows = [train_rows[i] for i in order[:a.val_count]]
    fit_rows = [train_rows[i] for i in order[a.val_count:]]
    fit = [SegImage(r, a.scale, a.clahe) for r in fit_rows]
    val = [SegImage(r, a.scale, a.clahe) for r in val_rows]
    print(f"[seg] loaded {len(fit)} train + {len(val)} val photos of {fit[0].rgb.shape[:2]} in {time.time() - t0:.0f}s")

    dl = DataLoader(CropDataset(fit, a.crops_per_epoch, a.crop, seed=a.seed), batch_size=a.batch_size,
                    shuffle=True, num_workers=a.workers, pin_memory=device.type == "cuda", drop_last=True,
                    persistent_workers=a.workers > 0)
    model = UNetResNet34(len(LESIONS), pretrained=not a.no_pretrained).to(device)
    loss_fn = BCEDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps, warm = a.epochs * len(dl), len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    amp = not a.no_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    os.makedirs(a.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(a.ckpt_dir, f"seg_{run}.pt")
    best, history, t_train = -1.0, [], time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        rec = {"epoch": epoch, "train_loss": tot / n}
        if epoch % a.val_every == 0 or epoch == a.epochs:
            accs, _ = predict_set(model, val, device, a)
            auprs = [acc.aupr() for acc in accs]
            rec["val_aupr"] = dict(zip(LESIONS, auprs))
            score = float(np.nanmean(auprs))
            rec["val_mean_aupr"] = score
            if score > best:
                best = score
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "clahe": a.clahe, "scale": a.scale}, ckpt_path)
        history.append(rec)
        print(f"[seg] {rec}", flush=True)
    train_seconds = time.time() - t_train

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    val_accs, _ = predict_set(model, val, device, a)
    thresholds = {k: val_accs[i].best_threshold() for i, k in enumerate(LESIONS)}
    print(f"[seg] thresholds chosen on validation: {thresholds}")
    del fit, val

    # ---- test ----
    accs = [SegAccumulator() for _ in LESIONS]
    det = {k: {"gt_lesions": 0, "found": 0, "pred_lesions": 0, "correct": 0} for k in LESIONS}
    rows, t_inf, overlay_dir = [], 0.0, os.path.join(a.results_dir, f"overlays_{run}")
    os.makedirs(overlay_dir, exist_ok=True)
    for j, r in enumerate(test_rows):
        im = SegImage(r, a.scale, a.clahe)
        t1 = time.time()
        prob = sliding_window(model, im.rgb, device, tile=a.crop, overlap=a.overlap, batch=a.infer_batch,
                              amp=not a.no_amp, flip_tta=a.tta)
        t_inf += time.time() - t1
        gt = im.masks()
        pred = np.stack([prob[i] >= thresholds[k] for i, k in enumerate(LESIONS)])
        for i, k in enumerate(LESIONS):
            accs[i].update(prob[i], gt[i])
            d = lesion_detection(pred[i] & im.fov, gt[i], min_area=MIN_AREA[k])
            for key in det[k]:
                det[k][key] += d[key]
        qp, qg = quantify(pred, im.fov), quantify(gt, im.fov)
        for k in LESIONS:
            rows.append({"image": im.id, "lesion": k,
                         "pred_count": qp[k]["count"], "gt_count": qg[k]["count"],
                         "pred_area_px": qp[k]["total_area_px"], "gt_area_px": qg[k]["total_area_px"],
                         "pred_retina_pct": round(qp[k]["retina_share_pct"], 4),
                         "gt_retina_pct": round(qg[k]["retina_share_pct"], 4)})
        if j < a.overlays:
            cv2.imwrite(os.path.join(overlay_dir, f"{im.id}.png"), overlay(im.rgb, pred, gt)[..., ::-1])
        print(f"[seg] test {im.id} done", flush=True)

    per_lesion = {}
    for i, k in enumerate(LESIONS):
        sub = [x for x in rows if x["lesion"] == k]
        pa, ga = np.array([x["pred_area_px"] for x in sub]), np.array([x["gt_area_px"] for x in sub])
        pc, gc = np.array([x["pred_count"] for x in sub]), np.array([x["gt_count"] for x in sub])
        corr = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else None  # noqa: E731
        dd = det[k]
        per_lesion[k] = {
            "aupr": accs[i].aupr(),
            **accs[i].at_threshold(thresholds[k]),
            "lesion_sensitivity": dd["found"] / dd["gt_lesions"] if dd["gt_lesions"] else None,
            "lesion_precision": dd["correct"] / dd["pred_lesions"] if dd["pred_lesions"] else None,
            "detection_counts": dd,
            "area_correlation_pred_vs_gt": corr(pa, ga),
            "count_correlation_pred_vs_gt": corr(pc, gc),
            "images_with_lesion": int((ga > 0).sum()),
        }
    report = os.path.join(a.results_dir, f"lesion_report_{run}.csv")
    with open(report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = {"run": run, "config": vars(a), "params": count_parameters(model), "best_epoch": ckpt["epoch"],
           "best_val_mean_aupr": best, "thresholds": thresholds, "history": history,
           "train_seconds": train_seconds, "test_images": len(test_rows),
           "test_seconds_per_image": t_inf / len(test_rows),
           "test": per_lesion,
           "test_mean_aupr": float(np.nanmean([per_lesion[k]["aupr"] for k in LESIONS])),
           "test_mean_dice": float(np.mean([per_lesion[k]["dice"] for k in LESIONS]))}
    save_json(res, os.path.join(a.results_dir, f"segmentation_{run}.json"))
    for k in LESIONS:
        p = per_lesion[k]
        print(f"[seg] TEST {k}: AUPR={p['aupr']:.4f} Dice={p['dice']:.4f} IoU={p['iou']:.4f} "
              f"lesion sens={p['lesion_sensitivity']} prec={p['lesion_precision']}")


if __name__ == "__main__":
    main()
