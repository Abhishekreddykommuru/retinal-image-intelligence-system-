# Retinal Image Intelligence System

Diabetic retinopathy (DR) analysis of retina photographs: severity grading,
segmentation of four lesion types at full resolution, and lesion-level detection
and measurement. Dataset: IDRiD (Indian Diabetic Retinopathy Image Dataset).

> Research prototype. Not a medical device and not clinically validated.


## Design documents

- [design/details.md](design/details.md): the problem, data, every stage and metric explained from zero
- [design/implementation.md](design/implementation.md): the code, file by file and function by function
- [design/interview_questions.md](design/interview_questions.md): likely interview questions with full answers

---

## 1. The problem

High blood sugar damages the small blood vessels of the retina. Left unnoticed,
diabetic retinopathy is a leading cause of preventable blindness, and screening
millions of diabetic patients needs far more eye specialists than exist. Screening
uses a **fundus photograph** (a colour photo of the back of the eye). The grader
looks for four kinds of lesions:

| Lesion | Looks like | Size in an IDRiD photo |
|---|---|---|
| Microaneurysms (MA) | tiny dark-red dots, the earliest sign | often 3-15 pixels across |
| Haemorrhages (HE) | dark-red blots of leaked blood | tens to hundreds of pixels |
| Hard exudates (EX) | bright yellow deposits of leaked lipid | small, sharp-edged, often clustered |
| Soft exudates (SE) | pale, fluffy "cotton-wool" spots | medium, blurry edges |

and assigns a **severity grade 0-4** (no DR, mild, moderate, severe
non-proliferative, proliferative).

What makes it hard:

* **Tiny lesions in a big image.** Photos are 4288x2848. Shrinking one to a typical
  network input (512 px) divides each side by ~8, and a microaneurysm vanishes.
* **Ordered labels.** Grade 3 vs 4 is a small mistake; grade 0 vs 4 is a serious
  one. Plain classification treats both the same.
* **Little, imbalanced data.** 413 grading photos (grade 1 is rare) and only 54
  photos with lesion masks.

## 2. Data — IDRiD

Two **separate** photo collections (different photos, different labels):

| Collection | Train | Test | Labels |
|---|---|---|---|
| Disease grading | 413 | 103 | DR grade 0-4, macular-edema risk 0-2 |
| Lesion segmentation | 54 | 27 | binary mask per lesion type (MA, HE, EX, SE); no SE / HE mask = none marked |

So grading and segmentation are trained and evaluated separately. Official test
sets are used only for the final numbers; model selection uses a validation split
carved from the training photos.

## 3. Approach

```
 Fundus photo 4288 x 2848
   │
   ├─ Preprocessing: field-of-view mask (retina disc vs black border), crop, optional CLAHE
   │
   ├─ A. Grading ──── whole retina resized to 512 → EfficientNet-B0 / ResNet-50
   │                  → ordinal head: P(grade > k), k = 0..3 → grade, scored by QWK
   │
   └─ B. Lesions ──── 512x512 crops at FULL resolution → U-Net (ResNet-34 encoder)
                      → 4 probability maps (MA, HE, EX, SE), sliding window over the photo
                      → per-type threshold → connected components
                      → lesion count, area, share of retina; detection vs ground truth
```

### 3.1 Preprocessing (`ris/preprocess.py`)

* **Field of view:** the retina is the largest bright region; the black border is
  excluded (from training crops and from the "share of retina" denominator).
* **Crop** to the field of view so pixels are spent on the retina.
* **CLAHE** (contrast-limited adaptive histogram equalisation) on the lightness
  channel in LAB colour space: raises local contrast so faint lesions stand out
  without shifting hue. Compared with/without as an experiment.

### 3.2 Grading (`scripts/train_grading.py`)

* Photo → FOV crop → letterbox to 512x512.
* Backbones: ImageNet-pretrained **EfficientNet-B0** and **ResNet-50**.
* Two output heads, compared:
  * `ce` — 5 logits + cross-entropy (every mistake costs the same);
  * `ordinal` — 4 logits, logit *k* predicts P(grade > *k*), trained with binary
    cross-entropy on targets `[y>0, y>1, y>2, y>3]`; the predicted grade is the
    number of thresholds passed. The model is built around the order of grades.
* Augmentation: random rotation (any angle), scale 0.95-1.1, horizontal flip,
  brightness/contrast.
* 15% stratified validation split from the training set; model chosen by validation
  QWK; optional flip test-time augmentation.

### 3.3 Lesion segmentation (`ris/segment.py`, `scripts/train_segmentation.py`)

* **Full resolution.** Photos are kept at 4288x2848; the network sees 512x512 crops.
* **Lesion-aware sampling.** 70% of crops are centred near a pixel of a randomly
  chosen lesion type present in the photo (so rare, tiny lesions are seen often);
  30% are random crops inside the retina (so the model also learns what normal
  retina, vessels and the optic disc look like).
* **Model:** U-Net with an ImageNet-pretrained ResNet-34 encoder (24.4M params).
  Skip connections from 1/2, 1/4, 1/8 and 1/16 resolution bring back the fine
  detail lost by downsampling. **Four sigmoid outputs** (multi-label), one per
  lesion type.
* **Loss:** BCE + soft Dice per lesion type. Lesion pixels are often <0.1% of a
  crop; Dice measures overlap directly, so the background cannot dominate.
* **Inference:** sliding 512 window with 128 px overlap over the full photo; tile
  edges are down-weighted when averaging to avoid seams; optional flip TTA.
* **Model selection:** every 5 epochs the 6 held-out training photos are predicted
  in full; best mean AUPR is kept. One threshold per lesion type is then chosen on
  these photos (best Dice) — never on the test set.

### 3.4 Detection and quantification (`ris/quantify.py`)

* **Connected-component analysis** turns each predicted mask into individual lesions
  (8-connectivity, tiny specks below a per-type minimum area dropped).
* **Per photo, per lesion type:** count, total and mean area (pixels), share of the
  retina covered (%). Written to `results/lesion_report_<run>.csv` alongside the
  same numbers computed from the ground-truth masks.
* **Lesion-level detection:** a ground-truth lesion is *found* if a predicted lesion
  overlaps it (2 px tolerance); a predicted lesion is *correct* if it overlaps a
  ground-truth lesion → lesion sensitivity and precision.
* **Agreement of measurements:** correlation between predicted and true lesion
  area / count across test photos.

## 4. Metrics

| Task | Metric | Why |
|---|---|---|
| Grading | **Quadratic weighted kappa (QWK)** | agreement that penalises a disagreement by the square of its distance |
| Grading | accuracy, macro-F1, recall per grade, within-one-grade | macro-F1 and per-grade recall expose rare grades |
| Grading | referable-DR sensitivity / specificity (grade ≥ 2) | the screening decision |
| Segmentation | **AUPR** per lesion type | the official IDRiD metric; threshold-free and robust to class imbalance |
| Segmentation | Dice, IoU per lesion type | pixel overlap at the chosen threshold |
| Detection | lesion sensitivity / precision | does the system find individual lesions |
| Quantification | correlation of predicted vs true lesion area and count | are the measurements usable |

AUPR is computed over all test pixels from 1000-bin histograms (exact up to bin
width), so millions of pixels never need to be stored.

## 5. Published reference points (for context — not this project's results)

| Source | Task | Reported |
|---|---|---|
| Porwal et al., *Medical Image Analysis* 2020 (IDRiD challenge) | best lesion segmentation AUPR on the 27 test photos | roughly MA ≈ 0.50, HE ≈ 0.65, EX ≈ 0.89, SE ≈ 0.70 |

Check these against the paper's tables before quoting. Microaneurysms are the
hardest class for every method; low MA scores are expected.

## 6. Results

Generated by `python scripts/make_report.py` into **`results/RESULTS.md`** after the
runs. Every number there comes from the JSON/CSV files written by the scripts.

## 7. How to run (Kaggle)

1. New notebook → Accelerator **GPU (T4 or P100)** → Settings → **Internet on**
   (needed for ImageNet weights).
2. **Add data** → search Kaggle Datasets for *IDRiD* and attach a copy that contains
   both `A. Segmentation` and `B. Disease Grading` (or upload the official zip from
   IEEE DataPort). The code searches `/kaggle/input` for the files, whatever the
   folder names, and prints what it found.
3. Cells:

```bash
!git clone https://github.com/Abhishekreddykommuru/retinal-image-intelligence-system-.git
%cd retinal-image-intelligence-system-
!python tests/smoke_test.py            # optional, ~2 min on CPU: checks every stage
!bash scripts/kaggle_run_all.sh        # 4 grading runs + 2 segmentation runs, ~1.5-2 h
```

Or individually:

```bash
!python scripts/train_grading.py --backbone efficientnet_b0 --head ordinal --clahe --tta
!python scripts/train_segmentation.py --epochs 40 --tta
!python scripts/make_report.py
```

Download `results/` (JSON, CSV, overlays, `RESULTS.md`) and commit it.

## 8. Repository layout

```
ris/
  idrid.py       finds IDRiD files in any layout; grading + segmentation indexes
  preprocess.py  field-of-view mask, crop, CLAHE, letterbox
  models.py      grade classifier (CE / ordinal head), ResNet-34 U-Net
  segment.py     full-resolution images, lesion-aware crop sampler, sliding-window inference
  quantify.py    connected components, lesion measurements, lesion-level matching, overlays
  metrics.py     QWK, macro-F1, per-grade recall, histogram AUPR/Dice/IoU
scripts/
  train_grading.py  train_segmentation.py  make_report.py  kaggle_run_all.sh
tests/smoke_test.py   synthetic IDRiD-layout end-to-end test
results/              JSON, CSV, overlays, RESULTS.md (committed after runs)
```

## 9. Limitations

* 54 segmentation photos from one camera; no external validation set.
* Grading uses the whole retina at 512 px, so it relies on larger lesions; feeding
  the segmentation maps into the grader is a natural next step.
* Pixel areas are not physical areas (no calibration).

## 10. References

* P. Porwal et al., *Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for
  Diabetic Retinopathy Screening Research*, Data 2018.
* P. Porwal et al., *IDRiD: Diabetic Retinopathy – Segmentation and Grading Challenge*,
  Medical Image Analysis 2020.
* O. Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image
  Segmentation*, MICCAI 2015.
* W. Cao et al., *Rank consistent ordinal regression for neural networks* (CORAL),
  Pattern Recognition Letters 2020.
* K. Zuiderveld, *Contrast Limited Adaptive Histogram Equalization*, Graphics Gems IV 1994.
