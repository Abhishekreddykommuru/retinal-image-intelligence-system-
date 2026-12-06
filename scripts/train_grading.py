"""Diabetic retinopathy grading (0-4) on IDRiD.

    python scripts/train_grading.py --data-root /kaggle/input --backbone efficientnet_b0 --head ordinal --clahe

Validation = a stratified 15% of the official training set (model selection by QWK).
Test = the official 103-image test set, used once at the end.

Writes checkpoints/grading_<run>.pt and results/grading_<run>.json
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ris.idrid import describe, index_idrid  # noqa: E402
from ris.metrics import grading_metrics  # noqa: E402
from ris.models import GradeClassifier, count_parameters, ordinal_targets  # noqa: E402
from ris.preprocess import prepare_grading_image  # noqa: E402
from ris.segment import to_tensor  # noqa: E402
from ris.utils import get_device, save_json, seed_everything  # noqa: E402


class GradingDataset(Dataset):
    def __init__(self, images, labels, augment):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i]
        if self.augment:
            rng = np.random.default_rng()
            s = img.shape[0]
            m = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-180, 180), rng.uniform(0.95, 1.1))
            img = cv2.warpAffine(img, m, (s, s), borderValue=(0, 0, 0))
            if rng.random() < 0.5:
                img = img[:, ::-1]
            img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)
            img = img.astype(np.uint8)
        return to_tensor(np.ascontiguousarray(img)), torch.tensor(self.labels[i], dtype=torch.long)


def load_images(rows, size, clahe):
    t0 = time.time()
    imgs = [prepare_grading_image(r["path"], size, clahe) for r in rows]
    print(f"[grading] preprocessed {len(rows)} images in {time.time() - t0:.0f}s")
    return imgs


@torch.no_grad()
def evaluate(model, loader, device, amp, tta=False):
    model.eval()
    preds, ys, probs = [], [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x).float()
            if tta:
                logits = 0.5 * (logits + model(torch.flip(x, dims=(3,))).float())
        preds.append(model.predict_grade(logits).cpu())
        probs.append(model.grade_probs(logits).cpu())
        ys.append(y)
    return torch.cat(preds).numpy(), torch.cat(ys).numpy(), torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--backbone", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50", "resnet18"])
    ap.add_argument("--head", default="ordinal", choices=["ce", "ordinal"])
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--class-weights", action="store_true", help="inverse-frequency weights (ce head only)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()

    seed_everything(a.seed)
    device, amp = get_device(), not a.no_amp
    run = a.run_name or f"{a.backbone}_{a.head}{'_clahe' if a.clahe else ''}"
    idx = index_idrid(a.data_root)
    print(describe(idx))
    rows, test_rows = idx["grading"]["train"], idx["grading"]["test"]
    if not rows or not test_rows:
        raise SystemExit("IDRiD disease-grading images/labels not found under --data-root")

    y_all = np.array([r["dr"] for r in rows])
    tr_i, va_i = train_test_split(np.arange(len(rows)), test_size=a.val_frac, stratify=y_all, random_state=a.seed)
    imgs = load_images(rows, a.size, a.clahe)
    test_imgs = load_images(test_rows, a.size, a.clahe)
    y_test = np.array([r["dr"] for r in test_rows])

    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda")
    train_dl = DataLoader(GradingDataset([imgs[i] for i in tr_i], y_all[tr_i], True), a.batch_size,
                          shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(GradingDataset([imgs[i] for i in va_i], y_all[va_i], False), a.batch_size * 2, **kw)
    test_dl = DataLoader(GradingDataset(test_imgs, y_test, False), a.batch_size * 2, **kw)

    model = GradeClassifier(a.backbone, a.head, pretrained=not a.no_pretrained).to(device)
    if a.head == "ce":
        weight = None
        if a.class_weights:
            counts = np.bincount(y_all[tr_i], minlength=5).astype(np.float32)
            weight = torch.tensor(counts.sum() / (5 * np.maximum(counts, 1)), device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    else:
        bce = nn.BCEWithLogitsLoss()
        loss_fn = lambda logits, y: bce(logits, ordinal_targets(y))  # noqa: E731
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(train_dl)
    warm = max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    os.makedirs(a.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(a.ckpt_dir, f"grading_{run}.pt")
    best, history, t_start = (-2.0, -1.0), [], time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        vp, vy, _ = evaluate(model, val_dl, device, amp)
        vm = grading_metrics(vy, vp)
        history.append({"epoch": epoch, "train_loss": tot / n, "val_qwk": vm["qwk"], "val_acc": vm["accuracy"]})
        print(f"[grading] epoch {epoch:02d} loss {tot / n:.4f} val QWK {vm['qwk']:.4f} acc {vm['accuracy']:.3f}", flush=True)
        if (vm["qwk"], vm["accuracy"]) > best:
            best = (vm["qwk"], vm["accuracy"])
            torch.save({"backbone": a.backbone, "head": a.head, "clahe": a.clahe, "size": a.size,
                        "state_dict": model.state_dict(), "epoch": epoch}, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    tp, ty, tprob = evaluate(model, test_dl, device, amp, tta=a.tta)
    test = grading_metrics(ty, tp)
    res = {"run": run, "config": vars(a), "params": count_parameters(model), "best_epoch": ckpt["epoch"],
           "best_val_qwk": best[0], "history": history, "train_seconds": time.time() - t_start,
           "n_train": len(tr_i), "n_val": len(va_i), "test": test,
           "test_predictions": [{"id": r["id"], "true": int(t), "pred": int(p)} for r, t, p in zip(test_rows, ty, tp)]}
    save_json(res, os.path.join(a.results_dir, f"grading_{run}.json"))
    print(f"[grading] TEST {run}: QWK={test['qwk']:.4f} acc={test['accuracy']:.4f} "
          f"macroF1={test['macro_f1']:.4f} referable sens/spec={test['referable_dr']}")


if __name__ == "__main__":
    main()
