"""End-to-end smoke test on a synthetic IDRiD-shaped dataset (CPU, ~2 minutes).

Recreates the official folder layout with small fake fundus photos so every stage
(indexing, preprocessing, grading, segmentation, quantification, report) is exercised.

    python tests/smoke_test.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

os.environ.setdefault("RIS_DEVICE", "cpu")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
H, W = 480, 720


def fundus(rng, grade):
    img = np.zeros((H, W, 3), np.uint8)
    cv2.circle(img, (W // 2, H // 2), H // 2 - 5, (190, 90, 40), -1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    masks = {k: np.zeros((H, W), np.uint8) for k in ["MA", "HE", "EX", "SE"]}
    for _ in range(grade * 6):
        y, x = rng.integers(H // 2 - 150, H // 2 + 150), rng.integers(W // 2 - 150, W // 2 + 150)
        k = ["MA", "HE", "EX", "SE"][rng.integers(4)]
        r, col = {"MA": (2, (120, 20, 20)), "HE": (7, (90, 10, 10)), "EX": (4, (250, 240, 120)),
                  "SE": (9, (235, 225, 200))}[k]
        cv2.circle(img, (int(x), int(y)), r, col, -1)
        cv2.circle(masks[k], (int(x), int(y)), r, 255, -1)
    return img, masks


def build(root, rng):
    g = os.path.join(root, "B. Disease Grading")
    s = os.path.join(root, "A. Segmentation")
    for split, n, letter in [("Training", 40, "a"), ("Testing", 15, "b")]:
        d = os.path.join(g, "1. Original Images", f"{letter}. {split} Set")
        os.makedirs(d)
        os.makedirs(os.path.join(g, "2. Groundtruths"), exist_ok=True)
        lines = ["Image name,Retinopathy grade,Risk of macular edema "]
        for i in range(1, n + 1):
            grade = int(rng.integers(5))
            img, _ = fundus(rng, grade)
            cv2.imwrite(os.path.join(d, f"IDRiD_{i:03d}.jpg"), img[..., ::-1])
            lines.append(f"IDRiD_{i:03d},{grade},0")
        with open(os.path.join(g, "2. Groundtruths", f"{letter}. IDRiD_Disease Grading_{split} Labels.csv"), "w") as f:
            f.write("\n".join(lines) + "\n")
    names = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates", "SE": "4. Soft Exudates"}
    for split, ids, letter in [("Training", range(1, 13), "a"), ("Testing", range(55, 60), "b")]:
        d = os.path.join(s, "1. Original Images", f"{letter}. {split} Set")
        os.makedirs(d)
        for i in ids:
            img, masks = fundus(rng, 4)
            cv2.imwrite(os.path.join(d, f"IDRiD_{i:02d}.jpg"), img[..., ::-1])
            for k, m in masks.items():
                if k == "SE" and i % 2:          # some photos have no soft-exudate mask, as in IDRiD
                    continue
                md = os.path.join(s, "2. All Segmentation Groundtruths", f"{letter}. {split} Set", names[k])
                os.makedirs(md, exist_ok=True)
                cv2.imwrite(os.path.join(md, f"IDRiD_{i:02d}_{k}.tif"), m)


def run(cmd):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    data = os.path.join(tmp, "idrid")
    build(data, rng)
    res, ck = os.path.join(tmp, "results"), os.path.join(tmp, "ckpt")

    from ris.idrid import describe, index_idrid
    idx = index_idrid(data)
    print(describe(idx))
    assert len(idx["grading"]["train"]) == 40 and len(idx["grading"]["test"]) == 15
    assert len(idx["segmentation"]["train"]) == 12 and len(idx["segmentation"]["test"]) == 5

    from ris.metrics import quadratic_weighted_kappa, SegAccumulator
    assert abs(quadratic_weighted_kappa([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) - 1) < 1e-9
    acc = SegAccumulator()
    acc.update(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0]))
    assert abs(acc.aupr() - 1.0) < 1e-9

    common = ["--data-root", data, "--workers", "0", "--no-pretrained", "--ckpt-dir", ck, "--results-dir", res]
    for head in ["ce", "ordinal"]:
        run([sys.executable, "scripts/train_grading.py", "--backbone", "resnet18", "--head", head, "--size", "128",
             "--epochs", "2", "--batch-size", "8", "--clahe", "--tta"] + common)
    run([sys.executable, "scripts/train_segmentation.py", "--crop", "128", "--overlap", "32", "--epochs", "2",
         "--crops-per-epoch", "16", "--batch-size", "4", "--val-count", "2", "--val-every", "1", "--tta"] + common)
    from scripts.make_report import main as report
    report(res)
    assert any(n.endswith(".png") for n in os.listdir(os.path.join(res, "overlays_unet_r34")))
    print("\nSMOKE TEST PASSED")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
