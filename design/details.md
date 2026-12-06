# Retinal Image Intelligence System — Project Details

This document explains the project from zero. You do not need to know anything about
eyes, medicine or deep learning to follow it. Every term is explained the first time it
appears.

- `details.md` (this file): what the problem is, why it is hard, what the system does, and why each design choice was made.
- `implementation.md`: how the code is built, file by file and function by function.
- `interview_questions.md`: questions an interviewer can ask, with full answers.

---

## 1. The medical problem in plain words

### 1.1 Diabetic retinopathy

The **retina** is the light-sensitive layer at the back of the eye. It is supplied with
blood by very small blood vessels.

In people with **diabetes**, high blood sugar slowly damages these small vessels. They
weaken, leak blood and fluid, and become blocked. This damage to the retina is called
**diabetic retinopathy (DR)**. Key facts:

- It is one of the leading causes of **preventable blindness** in working-age adults.
- Early on it has **no symptoms**: the patient sees normally until the damage is advanced.
- If caught early, treatment (laser, injections, blood-sugar control) can prevent most vision loss.
- So every diabetic patient should have their retina checked regularly. India alone has tens of millions of diabetic
  patients, far more than eye specialists can examine. Automated screening is a real need.

### 1.2 How the retina is checked: the fundus photograph

A **fundus camera** takes a colour photograph of the back of the eye through the pupil.
The photo shows a round orange-red disc (the retina) on a black background, with:

- **blood vessels** branching across it,
- the **optic disc** (a bright yellowish circle where the nerve leaves the eye),
- the **macula** (a darker area in the centre, responsible for sharp vision).

### 1.3 What the grader looks for: four lesion types

A **lesion** is a spot of damage. The four lesion types in this project:

| Lesion | Abbreviation | What it is | How it looks | Size in an IDRiD photo |
|---|---|---|---|---|
| Microaneurysm | **MA** | a tiny bulge in a weakened capillary wall; the earliest sign of DR | tiny dark-red dot | often only 3–15 pixels across |
| Haemorrhage | **HE** | blood leaked from a vessel | dark-red blot or flame shape | tens to hundreds of pixels |
| Hard exudate | **EX** | yellow fatty (lipid) deposits leaked from vessels | small bright yellow spots with sharp edges, often in clusters | small, numerous |
| Soft exudate (cotton-wool spot) | **SE** | swollen nerve fibres from blocked blood supply | pale, fluffy white patch with blurry edges | medium |

### 1.4 The severity grade

The overall disease severity is graded on the international 5-level scale:

| Grade | Name | Typical findings |
|---|---|---|
| 0 | No DR | no lesions |
| 1 | Mild non-proliferative DR | microaneurysms only |
| 2 | Moderate non-proliferative DR | more than just microaneurysms, less than severe |
| 3 | Severe non-proliferative DR | many haemorrhages in all four quadrants, venous beading, etc. |
| 4 | Proliferative DR | growth of new abnormal vessels; risk of severe vision loss |

**Referable DR** means grade **2 or higher**: the patient should be sent to an eye specialist.
For a screening programme, this yes/no decision is the most important output.

---

## 2. Why this is hard for a computer

1. **Tiny lesions in a huge image.** IDRiD photos are **4288 × 2848 pixels**. A typical
   network input is about 512 × 512. Shrinking the photo to that size divides each side
   by about 8, and a 5-pixel microaneurysm becomes smaller than a single pixel: it simply
   disappears. Any method that shrinks the whole photo cannot see microaneurysms.
2. **Severe imbalance.** Lesion pixels are often less than 0.1% of a crop, and less than
   1% of the whole photo. A model that predicts "no lesion anywhere" is 99% accurate
   per pixel and completely useless.
3. **Ordered labels.** Grades 0–4 are ordered. Predicting grade 3 for a true grade 4
   is a small mistake; predicting 0 for a true 4 (missing proliferative disease) is a serious one.
   Ordinary classification treats all mistakes as equal.
4. **Very little data.** Only **54** training photos have lesion masks, and **413** have grades,
   with some grades rare.
5. **Look-alikes.** Small vessel crossings and dark noise resemble microaneurysms; the bright optic disc
   and reflections resemble exudates.

---

## 3. The data: IDRiD

The **Indian Diabetic Retinopathy Image Dataset (IDRiD)** (Porwal et al., 2018) was collected
at an eye clinic in Nanded, Maharashtra, with a single fundus camera, and used in the
ISBI 2018 challenge.

It has two **separate** collections (different photos, different labels):

| Collection | Train | Test | Labels |
|---|---|---|---|
| A. Lesion segmentation | 54 | 27 | a pixel-level binary mask per lesion type (MA, HE, EX, SE; plus optic disc, not used). If a mask file is missing, that lesion type was not marked in that photo |
| B. Disease grading | 413 | 103 | DR grade 0–4 and macular-edema risk 0–2 per photo (the edema label is read but not used) |

Because the photos are different, **grading and segmentation are separate tasks**, trained and
evaluated separately.

**Validation:** the official test sets are used **only once**, for the final numbers. For model
selection, a validation set is carved from the training photos:

- grading: a **stratified 15%** of the 413 (stratified = each grade keeps its proportion), about 62 photos;
- segmentation: **6** of the 54 photos.

---

## 4. The full pipeline at a glance

```
 Fundus photo 4288 × 2848
   │
   ├─ Preprocessing: field-of-view mask (retina vs black border), crop, optional CLAHE contrast enhancement
   │
   ├─ A. GRADING ────── whole retina, letterboxed to 512 × 512
   │                    → EfficientNet-B0 or ResNet-50 (ImageNet-pretrained)
   │                    → ordinal head: 4 outputs, P(grade > k) for k = 0..3
   │                    → grade = number of thresholds passed
   │                    → scored by quadratic weighted kappa (QWK)
   │
   └─ B. LESIONS ────── 512 × 512 crops at FULL resolution (lesion-centred sampling for training)
                        → U-Net with a ResNet-34 encoder → 4 probability maps (MA, HE, EX, SE)
                        → sliding window over the whole photo with weighted blending
                        → one threshold per lesion type (chosen on validation)
                        → connected components → individual lesions
                        → count, area, share of retina; lesion-level detection vs ground truth
                        → AUPR, Dice, IoU per lesion type
```

---

## 5. Each stage explained

### 5.1 Preprocessing

**Field-of-view (FOV) mask.** The retina is a bright disc; the rest is black. The code:

1. marks pixels whose brightest channel is above 15,
2. removes specks with a morphological opening,
3. keeps the **largest connected region** (the retina),
4. fills holes inside it (dark lesions inside the retina must stay inside the mask).

The FOV is used to crop the photo, to sample training crops inside the retina, to restrict lesion counting
to the retina, and as the denominator for "share of retina covered".

**Crop to the FOV** so the model's pixels are spent on the retina, not the black border.

**CLAHE (Contrast-Limited Adaptive Histogram Equalisation).** Fundus photos are often dim or unevenly
lit. CLAHE:

- splits the image into an 8 × 8 grid of tiles and equalises the histogram of each tile
  (spreads the brightness values out, increasing local contrast);
- **limits** the contrast gain (clip limit 2.0) so noise is not amplified;
- blends tile borders smoothly.

It is applied only to the **lightness (L)** channel of the **LAB** colour space, so contrast increases
**without shifting colours**: red stays red, yellow stays yellow. Faint lesions stand out more.
It is an **experiment**: runs with and without CLAHE are compared.

**Letterbox (grading only).** The cropped retina is resized to fit inside 512 × 512 keeping its aspect
ratio, and padded with black. Stretching would distort the round retina.

### 5.2 Part A: DR grading

**Backbones:** ImageNet-pretrained **EfficientNet-B0** (about 4M parameters) and **ResNet-50**
(about 23.5M). The final classification layer is removed; a new head (dropout 0.3 + linear) is added.

**Two heads compared:**

| Head | Outputs | Training target | Prediction | What it assumes |
|---|---|---|---|---|
| `ce` (standard) | 5 logits, one per grade | cross-entropy with label smoothing 0.05 | the grade with the highest probability | grades are unrelated categories; every mistake costs the same |
| `ordinal` | 4 logits; logit *k* models **P(grade > k)** | binary cross-entropy against `[y>0, y>1, y>2, y>3]` (for grade 2: `[1, 1, 0, 0]`) | the **number of thresholds passed** (sigmoid > 0.5) | grades are ordered; the model answers "is it worse than 0? worse than 1? ..." |

**Why the ordinal head fits:** it builds the order into the model. Predicting a grade far from the truth
requires getting several of the threshold questions wrong, so large mistakes become less likely. This is
the idea behind ordinal regression methods such as CORAL (Cao et al., 2020). To get probabilities for each
grade, the code makes the four P(grade > k) values non-increasing (a cumulative minimum) and takes
differences: P(grade = k) = P(grade > k−1) − P(grade > k).

**Training recipe:**

| Choice | Value |
|---|---|
| Input | 512 × 512 letterboxed retina, optional CLAHE |
| Augmentation | rotation by any angle (−180° to 180°) with scale 0.95–1.1, horizontal flip, brightness × 0.85–1.15 and ± 12 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4 |
| Schedule | 1 epoch linear warm-up, then cosine decay |
| Epochs / batch | 30 / 16 |
| Mixed precision | yes, on GPU |
| Model selection | best **validation QWK** (accuracy breaks ties) |
| Test-time augmentation | average of the original and horizontally flipped image |
| Optional | inverse-frequency class weights for the `ce` head |

**Experiments run by the Kaggle script:**

1. EfficientNet-B0, `ce` head
2. EfficientNet-B0, `ordinal` head
3. EfficientNet-B0, `ordinal` head + CLAHE
4. ResNet-50, `ordinal` head + CLAHE

Comparing 1 and 2 isolates the effect of the ordinal head; 2 and 3 isolates CLAHE; 3 and 4 the backbone.

### 5.3 Part B: lesion segmentation

**Segmentation** means predicting a label for **every pixel**: here, four yes/no maps (is this
pixel part of an MA? an HE? an EX? an SE?). It is **multi-label**: one pixel may belong to more than one
type, so each type has its own sigmoid output (not one softmax across types).

**Full resolution.** Photos are kept at 4288 × 2848 so microaneurysms survive. The network sees
**512 × 512 crops**.

**Lesion-aware crop sampling.** If crops were taken at random, most would contain no lesions at all,
and the rare lesion types would almost never be seen. So:

- **70%** of crops are centred near a pixel of a **randomly chosen lesion type present in that photo**
  (with a random offset of up to a third of the crop size, so the lesion is not always in the exact centre).
  Choosing the lesion **type** first (not a random lesion pixel) means rare types like soft exudates get
  as many crops as common ones.
- **30%** are random crops inside the retina, so the model also learns what normal retina, vessels and the
  optic disc look like (this reduces false positives).
- 1,000 crops per epoch, 40 epochs, batch 8.

**Augmentation:** random 90° rotations and flips (applied to image and mask together);
brightness × 0.85–1.15, ± 15, and gamma 0.85–1.15 (image only).

**The model: U-Net with a ResNet-34 encoder (about 24.4M parameters).**

A **U-Net** (Ronneberger et al., 2015) has two halves:

- the **encoder** (contracting path) repeatedly downsamples the image and learns *what* is in it
  (here, an ImageNet-pretrained ResNet-34, producing features at 1/2, 1/4, 1/8, 1/16 and 1/32 of the input size);
- the **decoder** (expanding path) upsamples back to full resolution to decide *where* things are.

**Skip connections** copy the encoder features at each resolution directly to the decoder at the same
resolution, where they are concatenated. Downsampling throws away fine spatial detail; the skips bring it
back. Without them, a lesion 5 pixels wide could not be outlined. The final 1 × 1 convolution gives
4 logit maps at the full crop resolution.

**Loss: BCE + soft Dice.**

- **Binary cross-entropy (BCE)** scores every pixel independently. Because 99.9% of pixels are
  background, BCE alone lets the model get a low loss by predicting background everywhere.
- **Soft Dice loss** = 1 − Dice computed on probabilities (not thresholded), separately for each lesion type,
  then averaged. Dice measures **overlap** with the lesion, so background pixels cannot dominate it.
- The sum combines stable per-pixel gradients (BCE) with a direct push towards overlap (Dice).

**Sliding-window inference.** At test time, a 512 × 512 window slides over the full photo with
**128 pixels of overlap** (stride 384). Where windows overlap, predictions are averaged with **weights that
are high in a tile's centre and fall off towards its edges**, because a CNN is less reliable near the
borders of its input (less context, zero padding). This hides seams between tiles. An optional flip TTA
averages the prediction of the tile and of its mirror image.

**Model selection and thresholds.**

- Every 5 epochs, the 6 validation photos are predicted **in full** with the sliding window, and the model
  with the best **mean AUPR** across the four lesion types is kept.
- Then, for each lesion type, the probability threshold (0.05 to 0.95, step 0.05) with the best **Dice** on
  the validation photos is chosen. Different lesion types need different thresholds (tiny MAs usually
  need a lower one). Thresholds are **never** chosen on the test set.

### 5.4 Part B, continued: detection and quantification

Segmentation gives pixels; a clinician thinks in **lesions** ("12 microaneurysms, 3 haemorrhages").

**Connected-component analysis** groups touching predicted pixels (8-connectivity: including diagonal
neighbours) into individual lesions. Components smaller than a minimum area are dropped as noise
(MA 3 px, HE 10 px, EX 5 px, SE 20 px).

**Per photo, per lesion type**, the system reports:

- **count** of lesions,
- **total and mean area** in pixels,
- **share of the retina covered** (%) = lesion pixels / FOV pixels.

The same measurements are computed from the ground-truth masks, written side by side to
`results/lesion_report_<run>.csv`, and their **correlation** across test photos is reported
("does the predicted lesion load track the true lesion load?").

**Lesion-level detection:**

- a ground-truth lesion is **found** if a predicted lesion overlaps it (with a 2-pixel tolerance);
- a predicted lesion is **correct** if it overlaps some ground-truth lesion;
- **lesion sensitivity** = found / all ground-truth lesions; **lesion precision** = correct / all predicted lesions.

**Overlay images** show the photo with predicted lesion outlines (one colour per type) next to the
ground truth. Tiny lesions are dilated at full resolution before the image is shrunk, so they remain visible.

---

## 6. How results are measured

### 6.1 Grading

| Metric | Meaning | Why |
|---|---|---|
| **Quadratic weighted kappa (QWK)** | agreement between predicted and true grades, corrected for chance, where a disagreement of *d* grades is penalised by *d²* | the standard DR grading metric; rewards being close |
| Accuracy | share of exactly correct grades | easy to understand, ignores how wrong |
| Macro-F1 | F1 averaged over the 5 grades equally | exposes poor performance on rare grades |
| Recall per grade | share of each true grade predicted correctly | shows which grades fail |
| Within-one-grade accuracy | share of predictions at most one grade away | clinically tolerable errors |
| Referable-DR sensitivity / specificity | treating grade ≥ 2 as positive | the screening decision |

**QWK in detail:** build the 5 × 5 confusion matrix *O* (rows = true grade, columns = predicted).
Build the matrix *E* expected by chance (outer product of the row and column totals, divided by *N*).
Weights *w(i, j) = (i − j)² / 16*. Then **QWK = 1 − Σ w·O / Σ w·E**.
1 = perfect agreement, 0 = chance level, negative = worse than chance. Predicting 4 for a true 0 is
penalised 16× more than predicting 1.

### 6.2 Segmentation

| Metric | Meaning |
|---|---|
| **AUPR** (area under the precision–recall curve) per lesion type | the **official IDRiD segmentation metric**. Threshold-free and robust to imbalance: unlike ROC-AUC, it is not inflated by the millions of easy background pixels |
| Dice, IoU per lesion type | pixel overlap at the chosen threshold, pooled over all test pixels |
| Lesion sensitivity / precision | do we find individual lesions, and are our detections real |
| Correlation of predicted vs true lesion area and count | are the measurements usable |

**Memory-efficient AUPR:** the 27 test photos have over 300 million pixels. Instead of storing every
probability, the code keeps two **1000-bin histograms** per lesion type (one for lesion pixels, one for
background pixels). Precision and recall at every threshold, and therefore AUPR, Dice and IoU, can be
computed from these histograms exactly up to the bin width (0.001).

---

## 7. Results

All numbers are produced by the scripts into `results/*.json` and `results/lesion_report_*.csv`,
and collected into **`results/RESULTS.md`** by `scripts/make_report.py`. Nothing is typed in by hand.

> **Pending:** the Kaggle run has not finished yet. After it does, copy the key numbers here:
> grading test QWK per run, referable-DR sensitivity/specificity, segmentation AUPR and Dice per lesion type,
> lesion sensitivity/precision, and area/count correlations.

**Published reference point (context, not this project's results):** the IDRiD challenge paper
(Porwal et al., *Medical Image Analysis*, 2020) reports the best lesion segmentation AUPR on the
27 test photos of roughly **MA ≈ 0.50, HE ≈ 0.65, EX ≈ 0.89, SE ≈ 0.70**. Check the paper's tables before quoting.
Microaneurysms are the hardest class for every method; low MA scores are expected.

---

## 8. Limitations (be ready to say these yourself)

1. **Small data from one camera and one clinic.** 54 segmentation photos; no external validation set.
   Performance on other cameras and populations is unknown.
2. **Grading and segmentation are separate.** The grader sees the whole retina at 512 px, so it cannot see
   microaneurysms and relies on larger lesions. Feeding the lesion maps or counts into the grader is a natural next step.
3. **Pixel areas are not physical areas.** Converting to mm² needs camera calibration.
4. **Small validation sets** (6 photos for segmentation, about 62 for grading), so model selection is noisy.
5. **Annotation noise.** Lesion borders, especially soft exudates and microaneurysms, are hard to mark consistently.
6. **Macular edema** labels are not used.

## 9. What I would do next

1. **Combine the two tasks:** use lesion counts/areas as extra inputs to the grader, or a multi-task model.
2. **Train the grader on a larger dataset** (EyePACS/Kaggle DR, APTOS, Messidor-2), then evaluate on IDRiD.
3. **Cross-validation** (for example 5-fold on the 54 segmentation photos) to get more reliable estimates.
4. **Better small-lesion detection:** a higher-resolution decoder output, focal or Tversky loss, or a dedicated MA detector.
5. **Explainability:** Grad-CAM on the grader to check it looks at lesions, not artefacts.
6. **Calibration and an operating point** chosen for referable-DR screening (for example ≥ 90% sensitivity).

## 10. References

- P. Porwal et al., *Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research*, Data 2018.
- P. Porwal et al., *IDRiD: Diabetic Retinopathy – Segmentation and Grading Challenge*, Medical Image Analysis 2020.
- O. Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- W. Cao, V. Mirjalili, S. Raschka, *Rank consistent ordinal regression for neural networks (CORAL)*, Pattern Recognition Letters 2020.
- K. Zuiderveld, *Contrast Limited Adaptive Histogram Equalization*, Graphics Gems IV, 1994.
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016; M. Tan, Q. Le, *EfficientNet*, ICML 2019.
- F. Milletari et al., *V-Net* (soft Dice loss), 3DV 2016.
