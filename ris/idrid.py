"""Locate IDRiD files wherever they are unpacked (official zip layout or a Kaggle mirror).

IDRiD (Porwal et al., 2018) has two separate image collections:

  Disease grading   413 train + 103 test photos, each with a DR grade (0-4) and a
                    macular-edema risk grade (0-2). Names: IDRiD_001.jpg ...
                    (train and test reuse the same names, so the folder decides the split)
  Lesion segmentation  54 train + 27 test photos (IDRiD_01 ... IDRiD_81) with one binary
                    mask per lesion type: MA (microaneurysms), HE (haemorrhages),
                    EX (hard exudates), SE (soft exudates). A missing mask file means
                    that lesion type was not marked in that image.

The two collections are different photos, so grading and segmentation are trained
and evaluated separately.
"""
import csv
import os
import re

LESIONS = ["MA", "HE", "EX", "SE"]
LESION_NAMES = {"MA": "microaneurysms", "HE": "haemorrhages", "EX": "hard exudates", "SE": "soft exudates"}


def _split_of(path: str):
    p = path.lower()
    if "train" in p:
        return "train"
    if "test" in p:
        return "test"
    return None


def _walk(roots):
    for root in roots:
        if os.path.isdir(root):
            for dirpath, _, files in os.walk(root):
                for f in files:
                    yield os.path.join(dirpath, f)


def index_idrid(root: str) -> dict:
    roots = [root] + (["/kaggle/input"] if root != "/kaggle/input" else [])
    grading_imgs = {"train": {}, "test": {}}
    grading_csv = {}
    seg_imgs = {}
    seg_masks = {}
    for path in _walk(roots):
        name = os.path.basename(path)
        low = path.lower()
        m_mask = re.match(r"(IDRiD_\d{2})_(MA|HE|EX|SE|OD)\.tif{1,2}$", name, flags=re.I)
        if m_mask:
            seg_masks.setdefault(m_mask.group(1), {})[m_mask.group(2).upper()] = path
            continue
        if name.lower().endswith(".csv") and "grading" in low:
            split = _split_of(name) or _split_of(path)
            if split:
                grading_csv[split] = path
            continue
        m_img = re.match(r"(IDRiD_\d+)\.(jpe?g|png|tif)$", name, flags=re.I)
        if not m_img:
            continue
        stem = m_img.group(1)
        digits = len(stem.split("_")[1])
        if "grading" in low and digits == 3:
            split = _split_of(os.path.dirname(path))
            if split:
                grading_imgs[split][stem] = path
        elif "segmentation" in low and digits == 2:
            seg_imgs[stem] = path

    def read_labels(p):
        rows = {}
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                name = row.get("image name") or row.get("image") or ""
                if not name:
                    continue
                rows[os.path.splitext(name)[0]] = {
                    "dr": int(row["retinopathy grade"]),
                    "dme": int(row.get("risk of macular edema") or 0)}
        return rows

    grading = {}
    for split in ("train", "test"):
        if split in grading_csv:
            labels = read_labels(grading_csv[split])
            grading[split] = [{"id": k, "path": grading_imgs[split][k], **v}
                              for k, v in sorted(labels.items()) if k in grading_imgs[split]]

    seg = {"train": [], "test": []}
    for stem, path in sorted(seg_imgs.items()):
        num = int(stem.split("_")[1])
        split = _split_of(os.path.dirname(path)) or ("train" if num <= 54 else "test")
        masks = seg_masks.get(stem, {})
        seg[split].append({"id": stem, "path": path, "masks": {k: masks.get(k) for k in LESIONS}})
    return {"grading": grading, "segmentation": seg}


def describe(index: dict) -> str:
    g, s = index["grading"], index["segmentation"]
    out = []
    for split in ("train", "test"):
        rows = g.get(split, [])
        counts = [sum(1 for r in rows if r["dr"] == k) for k in range(5)]
        out.append(f"grading {split}: {len(rows)} images, DR grade counts 0-4 = {counts}")
    for split in ("train", "test"):
        rows = s[split]
        have = {k: sum(1 for r in rows if r["masks"][k]) for k in LESIONS}
        out.append(f"segmentation {split}: {len(rows)} images, masks present {have}")
    return "\n".join(out)
