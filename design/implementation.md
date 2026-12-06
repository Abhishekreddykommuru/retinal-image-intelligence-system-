# Retinal Image Intelligence System — Implementation

This document walks through the code: how it is organised, what every file and important
function does, how data flows through it, and how to run and test it. Read `details.md`
first for the background.

---

## 1. Repository layout

```
retinal-image-intelligence-system-/
├── ris/                        the library (all reusable logic)
│   ├── __init__.py
│   ├── utils.py                device choice, seeding, JSON save/load, timing
│   ├── idrid.py                finds IDRiD files in any folder layout; builds the indexes
│   ├── preprocess.py           field-of-view mask, crop, CLAHE, letterbox
│   ├── models.py               grade classifier (CE / ordinal head), ResNet-34 U-Net
│   ├── segment.py              full-resolution images, lesion-aware crop sampler, sliding-window inference
│   ├── quantify.py             connected components, measurements, lesion matching, overlays
│   └── metrics.py              QWK, macro-F1, per-grade recall, referable DR, histogram AUPR/Dice/IoU
├── scripts/
│   ├── train_grading.py        Part A: DR grading
│   ├── train_segmentation.py   Part B: segmentation + detection + quantification
│   ├── make_report.py          collects results/*.json into results/RESULTS.md
│   └── kaggle_run_all.sh       runs all experiments in order
├── tests/smoke_test.py         end-to-end test on a synthetic IDRiD-shaped dataset (CPU, ~2 min)
├── design/                     these documents
├── results/                    JSON, CSV, overlays, RESULTS.md (written by the scripts)
├── README.md
└── requirements.txt            torch, torchvision, numpy, opencv-python-headless, scikit-learn
```

**Design principle:** logic lives in `ris/`; `scripts/` are thin command-line programs; every
number is written to JSON/CSV by the scripts, and `make_report.py` builds the results tables only from
those files.

---

## 2. `ris/utils.py`

Same helpers as the pathology project:

- `seed_everything`: Python/NumPy/PyTorch seeds.
- `get_device`: CUDA → MPS → CPU. The `RIS_DEVICE` environment variable forces a device (the smoke test forces CPU).
- `save_json` / `load_json`.
- `timer`: a context manager that adds elapsed time to a dictionary.
- `sync`: CUDA synchronisation before timing.

---

## 3. `ris/idrid.py` — finding the data

Kaggle mirrors of IDRiD use different folder names, so the code **searches** instead of assuming a layout.

`index_idrid(root)` walks `root` (and `/kaggle/input`) and classifies every file by its name:

| Pattern | Meaning |
|---|---|
| `IDRiD_XX_MA.tif` (also HE, EX, SE, OD; `.tif` or `.tiff`) | segmentation mask of photo `IDRiD_XX` |
| a `.csv` with "grading" in its path and "train"/"test" in its name or path | grading labels for that split |
| `IDRiD_NNN.jpg` (3 digits) under a "grading" folder | grading photo; the split comes from the folder name (train and test reuse the same file names) |
| `IDRiD_NN.jpg` (2 digits) under a "segmentation" folder | segmentation photo; the split comes from the folder, or from the number (≤ 54 = train) |

- `read_labels(csv)` reads columns `Image name`, `Retinopathy grade`, `Risk of macular edema`. Header names are
  stripped and lower-cased, and the UTF-8 byte-order mark is handled, because the official CSV has a trailing space in a header.
- It returns:
  ```
  {"grading": {"train": [{"id", "path", "dr", "dme"}...], "test": [...]},
   "segmentation": {"train": [{"id", "path", "masks": {"MA": path or None, ...}}...], "test": [...]}}
  ```
- `describe(index)` prints image counts, grade counts and how many photos have each mask. It is printed at the start of
  every run, so a wrongly attached dataset is obvious immediately.

`LESIONS = ["MA", "HE", "EX", "SE"]`: this order is used everywhere (output channel *i* = `LESIONS[i]`).

---

## 4. `ris/preprocess.py`

| Function | What it does |
|---|---|
| `read_rgb(path)` | OpenCV reads BGR; converted to RGB |
| `read_mask(path, shape)` | `None` path → all-false mask (lesion not marked). Multi-channel masks are collapsed with `max`; resized with nearest-neighbour if the size differs; `> 0` → bool |
| `fov_mask(rgb, thresh=15)` | `max(R,G,B) > 15` → opening 5 × 5 → largest connected component → fill its outer contour (so dark lesions inside stay in the mask) |
| `fov_bbox(mask)` | bounding box of the FOV |
| `clahe_rgb(rgb, clip=2.0, grid=8)` | RGB → LAB, CLAHE on L only, back to RGB |
| `letterbox(rgb, size)` | aspect-preserving resize (`INTER_AREA`, best for shrinking) and centred black padding |
| `prepare_grading_image(path, size, clahe)` | read → FOV crop → optional CLAHE → letterbox |

---

## 5. `ris/models.py`

### 5.1 `GradeClassifier(backbone, head, pretrained)`

- `_backbone(name)` loads torchvision `efficientnet_b0`, `resnet50` or `resnet18` with ImageNet weights and replaces its
  classifier with `Identity`, returning the feature size (1280 for EfficientNet-B0, 2048 for ResNet-50).
- `head`: `Dropout(0.3) → Linear(dim, 5)` for `ce`, or `Linear(dim, 4)` for `ordinal`.
- `predict_grade(logits)`: `argmax` for `ce`; for `ordinal`, `(sigmoid(logits) > 0.5).sum(1)`, the number of thresholds passed.
- `grade_probs(logits)`: softmax for `ce`; for `ordinal`:
  ```
  p_gt = sigmoid(logits)                 # P(y > 0), P(y > 1), P(y > 2), P(y > 3)
  p_gt = cummin(p_gt)                    # force non-increasing (consistent ranks)
  cdf  = [1, p_gt..., 0]
  P(y = k) = cdf[k] - cdf[k+1]
  ```
- `ordinal_targets(y)`: `(y[:, None] > [0, 1, 2, 3]).float()`; for example y = 3 → `[1, 1, 1, 0]`.

### 5.2 `UNetResNet34(n_classes=4)`

```
input (3, 512, 512)
stem   = conv1 7×7 s2 + BN + ReLU            → s0: 64  × 256 × 256   (1/2)
pool   = maxpool s2                          →        64  × 128 × 128
enc1   = ResNet-34 layer1                    → e1: 64  × 128 × 128   (1/4)
enc2   = layer2                              → e2: 128 × 64  × 64    (1/8)
enc3   = layer3                              → e3: 256 × 32  × 32    (1/16)
enc4   = layer4                              → e4: 512 × 16  × 16    (1/32)

up4(e4, e3): upsample ×2 → concat e3 → 2×(conv3×3+BN+ReLU) → 256 × 32 × 32
up3(·, e2):                                                → 128 × 64 × 64
up2(·, e1):                                                → 64  × 128 × 128
up1(·, s0):                                                → 32  × 256 × 256
up0(·):     upsample ×2, no skip                           → 16  × 512 × 512
out: conv 1×1                                              → 4   × 512 × 512 (logits)
```

- `_Up(cin, cskip, cout)`: nearest-neighbour upsampling ×2, concatenation with the skip feature, then two 3 × 3 conv–BN–ReLU layers.
- About **24.4M parameters** (ResNet-34 encoder about 21M + decoder).
- Nearest upsampling + convolution (instead of transposed convolution) avoids checkerboard artefacts.

---

## 6. `scripts/train_grading.py` — Part A

### 6.1 Options

| Option | Default | Meaning |
|---|---|---|
| `--backbone` | efficientnet_b0 | efficientnet_b0, resnet50, resnet18 |
| `--head` | ordinal | ce, ordinal |
| `--clahe` | off | apply CLAHE |
| `--class-weights` | off | inverse-frequency weights (ce only) |
| `--size` | 512 | input size |
| `--epochs`, `--batch-size`, `--lr` | 30, 16, 3e-4 | |
| `--val-frac` | 0.15 | stratified validation share |
| `--tta` | off | flip TTA at test time |

### 6.2 Flow

1. `index_idrid` → print `describe`.
2. **Stratified split** of the 413 training photos with `train_test_split(stratify=grade, test_size=0.15, random_state=seed)`.
3. **Preprocess every photo once** (`load_images`) and keep the 512 × 512 results in memory. Decoding and
   cropping a 4288 × 2848 JPEG is slow; doing it once instead of every epoch makes training many times faster.
   516 images × 512 × 512 × 3 bytes ≈ 400 MB.
4. `GradingDataset`: for training, a random rotation (−180° to 180°) and scale (0.95–1.1) with `cv2.warpAffine`
   (black border), a horizontal flip with probability 0.5, then brightness/contrast jitter.
5. Model, loss:
   - `ce`: `CrossEntropyLoss(weight=optional, label_smoothing=0.05)`;
   - `ordinal`: `BCEWithLogitsLoss` on `ordinal_targets(y)`.
6. AdamW, warm-up for one epoch, cosine decay, `GradScaler` + `autocast`.
7. After each epoch: `evaluate` on validation → `grading_metrics` → keep the checkpoint with the best `(QWK, accuracy)`.
8. Reload the best checkpoint; evaluate the **test set once** (with flip TTA if asked: the average of the original and
   flipped image's logits).
9. Write `results/grading_<run>.json`: config, parameter count, best epoch, history, test metrics, and the per-image
   test predictions (id, true grade, predicted grade) for error analysis.

---

## 7. `ris/segment.py` — segmentation data and inference

### 7.1 `SegImage(rec, scale=1.0, clahe=False)`

Loads one full-resolution photo and prepares everything needed for crop sampling:

- `fov`: the FOV mask, computed **before** CLAHE (CLAHE could brighten the border).
- `rgb`: the photo (with CLAHE if asked).
- `bits`: the four lesion masks **packed into one `uint8` image** (MA = bit 0, HE = bit 1, EX = bit 2, SE = bit 3).
  Four separate bool masks of 4288 × 2848 would take 4× the memory; one byte per pixel holds all four.
- `lesion_px[k]`: coordinates of up to 20,000 randomly chosen pixels of each lesion type, used to centre crops.
- `masks()`: unpacks bits into a `(4, H, W)` bool array.

### 7.2 `CropDataset(images, crops_per_epoch=1000, size=512, p_lesion=0.7)`

`__getitem__`:
1. Pick a random photo.
2. With probability 0.7 (and if the photo has lesions): pick a random lesion **type** present, a random pixel of that type,
   and add a random offset of ± size/3. Otherwise pick a random FOV pixel (from a precomputed grid with step 8).
3. Clip the crop to the image borders and cut image and bits.
4. The same random `rot90` and flip on image and bits.
5. Photometric jitter on the image only: brightness × U(0.85, 1.15) + U(−15, 15), then gamma U(0.85, 1.15).
6. Unpack bits → `(4, 512, 512)` float mask; return `(image tensor, mask tensor)`.

`default_rng(None)` gives each call fresh randomness, so different DataLoader workers never repeat the same crops.

### 7.3 `sliding_window(model, rgb, tile=512, overlap=128, batch=8, flip_tta=False)`

1. Pad the image to at least one tile.
2. Tile origins every `stride = 384` pixels, plus a final tile flush with the bottom and right edges, so the whole image is covered.
3. **Blending weight** per tile: `w(y, x) = min(r(y), r(x))` where `r` rises linearly from 1 at the edge to `overlap` (128) and
   stays flat in the middle. So each pixel's prediction is a weighted average favouring the tile in which it lies most centrally.
4. Run tiles in batches of 8 with `autocast`; optional horizontal-flip TTA (predict the flipped tile, flip the result back, average).
5. Accumulate `Σ w·p` and `Σ w`, then divide → `(4, H, W)` probabilities.

---

## 8. `scripts/train_segmentation.py` — Part B

### 8.1 Options

| Option | Default | Meaning |
|---|---|---|
| `--scale` | 1.0 | 1.0 = full 4288 × 2848 resolution |
| `--clahe` | off | |
| `--crop`, `--overlap` | 512, 128 | crop/tile size and overlap |
| `--epochs`, `--crops-per-epoch`, `--batch-size` | 40, 1000, 8 | |
| `--val-count`, `--val-every` | 6, 5 | validation photos, how often to validate |
| `--tta` | off | flip TTA |
| `--overlays` | 6 | how many test overlays to save |

### 8.2 `BCEDiceLoss`

```
p     = sigmoid(logits)
inter = Σ over (batch, H, W) of p · target            # per lesion type
dice  = (2·inter + 1) / (Σp + Σtarget + 1)            # smooth = 1 avoids 0/0 for absent types
loss  = BCEWithLogits(logits, target) + mean over types of (1 − dice)
```
Dice is computed over the whole batch per lesion type. A batch with no SE pixels then gives a Dice
term that only penalises false SE predictions, instead of being undefined.

### 8.3 Flow

1. Index; random split of the 54 training photos into 48 for fitting and 6 for validation (seeded permutation).
2. Load all photos as `SegImage` at full resolution.
3. DataLoader over `CropDataset` (1,000 crops/epoch, batch 8, 4 workers, `persistent_workers`).
4. AdamW 3e-4, wd 1e-4, warm-up for one epoch, cosine decay, AMP.
5. Every 5 epochs (and the last): `predict_set` on the 6 validation photos at full resolution. A `SegAccumulator` per
   lesion type gives AUPR. If the mean AUPR (ignoring NaN for types absent from validation) is the best so far, save the checkpoint.
6. Reload the best checkpoint; predict validation again; `best_threshold()` per lesion type (best Dice on a 0.05–0.95 grid).
7. **Test**, for each of the 27 test photos:
   - full-resolution sliding window (timed);
   - update the AUPR/Dice accumulators with the probabilities;
   - threshold → predicted masks; `lesion_detection` per type (restricted to the FOV, with the type's minimum area);
   - `quantify` for prediction and ground truth → one CSV row per photo and lesion type;
   - save an overlay for the first 6 photos.
8. Per lesion type: AUPR, Dice/IoU/precision/recall at the chosen threshold, lesion sensitivity/precision, and Pearson
   correlation of predicted vs true area and count across photos (only when both vary).
9. Write `results/lesion_report_<run>.csv` and `results/segmentation_<run>.json` (including mean test AUPR, mean Dice and
   seconds per full-resolution image).

---

## 9. `ris/metrics.py`

- `confusion(y_true, y_pred, k=5)`: a 5 × 5 count matrix.
- `quadratic_weighted_kappa`: `w = (i − j)² / 16`, `E = outer(row totals, column totals) / N`, `QWK = 1 − Σ wO / Σ wE`.
  (Checked: identical gradings give exactly 1.)
- `grading_metrics`: accuracy, QWK, macro-F1 (`sklearn`, all 5 labels, zero_division = 0), within-one-grade,
  per-class recall, confusion matrix, referable DR (≥ 2) sensitivity/specificity.
- `SegAccumulator(bins=1000)`:
  - `update(prob, gt)`: bin index = `floor(prob × 1000)`; `bincount` of lesion pixels into `pos`, background into `neg`.
  - `at_threshold(t)`: TP = lesion pixels in bins ≥ t, FN = below, FP = background in bins ≥ t → Dice, IoU, precision, recall.
  - `aupr()`: sweep thresholds from high to low with cumulative sums; AUPR = Σ (recall_i − recall_{i−1}) × precision_i
    (step-wise, the same definition as `sklearn.average_precision_score`).
  - `best_threshold(grid)`: the grid value with the highest Dice.
  - (Checked: a perfect separation gives AUPR = 1.)

---

## 10. `ris/quantify.py`

| Function | What it does |
|---|---|
| `MIN_AREA` | `{"MA": 3, "HE": 10, "EX": 5, "SE": 20}` pixels |
| `components(mask, min_area)` | `cv2.connectedComponentsWithStats` (8-connectivity); returns labels, the kept component ids, stats and centroids |
| `quantify(masks, fov)` | per type: count, total area, mean area, % of retina (lesions inside the FOV only) |
| `lesion_detection(pred, gt, min_area, tol=2)` | dilates both masks by a 5 × 5 ellipse (2 px tolerance). **found** = ground-truth component ids present under the dilated prediction; **correct** = predicted component ids under the dilated ground truth. Uses `np.unique` over label images (vectorised), not a Python loop per lesion |
| `overlay(rgb, pred, gt, scale=0.25)` | downscaled photo with coloured outlines (MA red, HE yellow, EX cyan, SE magenta). Each mask is **dilated at full resolution before downscaling**, otherwise 3-pixel microaneurysms vanish when the image is shrunk 4×. Prediction and ground truth are placed side by side |

---

## 11. `scripts/make_report.py`

Builds `results/RESULTS.md` with:

- a grading table: run, parameters, best epoch, validation QWK, test QWK, accuracy, macro-F1, within-one, referable sensitivity/specificity, recall per grade;
- one segmentation table per run: AUPR, Dice, IoU, threshold, lesion sensitivity/precision, area and count correlations per lesion type, plus mean AUPR, mean Dice and seconds per image.

---

## 12. `scripts/kaggle_run_all.sh`

```
train_grading  efficientnet_b0  ce               --tta
train_grading  efficientnet_b0  ordinal          --tta
train_grading  efficientnet_b0  ordinal --clahe  --tta
train_grading  resnet50         ordinal --clahe  --tta
train_segmentation --epochs 40 --tta
train_segmentation --epochs 40 --tta --clahe
make_report
```
`set -euo pipefail`. Takes the data root as an optional argument (default `/kaggle/input`).

---

## 13. Testing: `tests/smoke_test.py`

Builds a **synthetic dataset with the official IDRiD folder layout**, then runs everything on CPU in about 2 minutes:

1. Fake fundus photos (720 × 480): an orange disc on black with noise; "lesions" drawn as small circles of the right colour
   and size per type (dark-red dots for MA, larger dark blots for HE, yellow for EX, pale for SE), with matching masks.
   Grading photos get more lesions for higher grades.
2. Official names and folders: `B. Disease Grading/1. Original Images/a. Training Set`, label CSVs with the official header
   (including the trailing space), `A. Segmentation/2. All Segmentation Groundtruths/.../1. Microaneurysms/IDRiD_01_MA.tif`.
   Some photos deliberately have no SE mask, as in the real dataset.
3. Asserts the indexer finds 40/15 grading and 12/5 segmentation photos.
4. Unit checks: QWK of a perfect grading = 1; AUPR of a perfect separation = 1.
5. Trains the grader with both heads (resnet18, 128 px, 2 epochs, CLAHE, TTA) and the segmenter (128 crops, 2 epochs,
   validation every epoch, TTA), then builds the report.
6. Asserts that overlay PNGs exist, then prints `SMOKE TEST PASSED`.

---

## 14. Running it on Kaggle

IDRiD is not downloadable from a public URL without registration, so it must be **attached as a Kaggle dataset**:
in the notebook, **Add Input** → search "IDRiD" → attach a copy that contains both `A. Segmentation` and `B. Disease Grading`.
The indexer searches `/kaggle/input` whatever the folder names are.

One cell (GPU, Internet on):
```python
import os
os.environ["PYTHONUNBUFFERED"] = "1"
!rm -rf /kaggle/working/retinal-image-intelligence-system-
!git clone https://github.com/Abhishekreddykommuru/retinal-image-intelligence-system-.git /kaggle/working/retinal-image-intelligence-system-
%cd /kaggle/working/retinal-image-intelligence-system-
!python tests/smoke_test.py && bash scripts/kaggle_run_all.sh && cat results/RESULTS.md && cd /kaggle/working && zip -rq retina_results.zip retinal-image-intelligence-system-/results
```
Then **Save Version → Save & Run All (Commit)**. Expected time is about 1.5–2 hours. The first lines printed by each script
(`describe`) show how many photos were found; if they are 0, the wrong dataset is attached.

---

## 15. Design decisions and problems solved during development

| Issue | Decision / fix |
|---|---|
| Microaneurysms disappear when photos are shrunk | train on 512 crops at full resolution; sliding-window inference |
| Rare lesion types almost never in random crops | choose the lesion **type** first, then a pixel of it (70% of crops) |
| Seams at tile borders | centre-weighted blending with 128 px overlap |
| Hundreds of millions of test pixels for AUPR | 1000-bin histograms instead of storing probabilities |
| Memory for four full-resolution masks per photo | pack them as bits in one `uint8` image |
| Slow per-lesion Python loops in matching and quantification | vectorised with label images and `np.unique` |
| Tiny lesions invisible in downscaled overlays | dilate at full resolution before downscaling |
| Kaggle mirrors with different folder names | search by file-name patterns, print what was found |
| Official CSV header has a trailing space and BOM | strip and lower-case headers; read with `utf-8-sig` |
| Slow JPEG decoding every epoch (grading) | preprocess all photos once and keep them in memory |
