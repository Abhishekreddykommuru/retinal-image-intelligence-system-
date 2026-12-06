# Retinal Image Intelligence System — Interview Questions and Answers

Answers are written the way you would say them in an interview: first person, direct, with
numbers where they exist. Short version first, detail after. Read `details.md` and
`implementation.md` first.

> **Numbers to fill in after the Kaggle run:** test QWK, referable-DR sensitivity/specificity,
> AUPR and Dice per lesion type, lesion sensitivity/precision. They are in `results/RESULTS.md`.
> Where an answer needs one, it says **[from RESULTS.md]**.

---

## Part A — The pitch

### A1. "Walk me through this project."
It's a diabetic retinopathy analysis system on the IDRiD fundus dataset, with two parts.

**Grading:** the model takes the whole retina and predicts the severity grade, 0 to 4. I used
ImageNet-pretrained EfficientNet-B0 and ResNet-50, and compared a standard 5-class head with an
**ordinal head** that predicts "is the grade above 0, above 1, above 2, above 3". I scored it with
quadratic weighted kappa, which penalises far-off mistakes more.

**Lesions:** a U-Net with a ResNet-34 encoder segments four lesion types: microaneurysms,
haemorrhages, hard exudates and soft exudates. Microaneurysms are only a few pixels wide and vanish
if you shrink the 4288-by-2848 photo, so I train on 512-pixel crops at full resolution, centred on
lesions, and predict with a sliding window. I then use connected-component analysis to turn masks
into individual lesions with counts, areas and the share of the retina they cover, and evaluate with
AUPR, Dice, IoU and lesion-level sensitivity and precision.

### A2. "Why this project?"
Diabetic retinopathy screening is a real, large-scale problem, especially in India: a huge number of
diabetic patients and too few ophthalmologists. Technically it covers classification, segmentation and
quantification in one system, with the classic medical-imaging challenges: tiny targets, heavy
imbalance, ordered labels and little data.

### A3. "What was the hardest part?"
**Microaneurysms.** They are 3 to 15 pixels wide in a 12-megapixel photo, so less than 0.1% of a crop
is lesion. I had to keep full resolution, oversample lesion regions during training, use a loss that
isn't dominated by background (BCE plus Dice), blend overlapping tiles so there are no seams, and pick
per-lesion thresholds on validation. MA is still the hardest class, as it is for every published method.

### A4. "What is your individual contribution?"
It's my own project end to end: data indexing, preprocessing, both models, training scripts,
sliding-window inference, metrics, lesion quantification, the automated synthetic-data test and the Kaggle runs.

---

## Part B — Medical background

### B1. "What is diabetic retinopathy?"
Damage to the retina's small blood vessels caused by long-term high blood sugar. The vessels weaken,
leak and get blocked. It's a leading cause of preventable blindness, and early on it has no symptoms,
so screening matters.

### B2. "Explain the four lesion types."
- **Microaneurysms:** tiny bulges in capillary walls that look like small dark-red dots. They are the earliest sign.
- **Haemorrhages:** leaked blood, which shows as larger dark-red blots.
- **Hard exudates:** leaked lipid deposits, bright yellow with sharp edges.
- **Soft exudates (cotton-wool spots):** swollen nerve fibres caused by blocked blood supply, pale and fluffy.

### B3. "What are the grades?"
- 0: no DR.
- 1: mild NPDR, microaneurysms only.
- 2: moderate NPDR.
- 3: severe NPDR.
- 4: proliferative DR, where new abnormal vessels grow.

NPDR means non-proliferative. **Referable DR** is grade 2 or above, the threshold for sending a patient to a specialist.

### B4. "What is a fundus image?"
A colour photo of the back of the eye taken through the pupil. It shows the retina as an orange disc
on a black background, with the vessels, the optic disc and the macula.

### B5. "What are the optic disc and macula and why do they matter for your model?"
The optic disc is the bright spot where the optic nerve leaves the eye; the macula is the central
region for sharp vision. The optic disc is bright and yellowish, so it can be confused with exudates.
That's one reason 30% of my training crops are random retina crops: the model must learn what normal
bright structures look like.

---

## Part C — Data

### C1. "Describe IDRiD."
Indian Diabetic Retinopathy Image Dataset, from a clinic in Nanded, Maharashtra, one camera, photos of
4288 by 2848 pixels. It has two separate collections:
- **Grading:** 413 training and 103 test photos with DR grade and macular-edema risk.
- **Segmentation:** 54 training and 27 test photos with pixel masks for MA, HE, EX and SE, plus the optic disc.

### C2. "Why train grading and segmentation separately?"
They are different photos with different labels: the grading photos have no masks, and the
segmentation photos have no grades in the same files. A joint model would need both labels on the same images.

### C3. "How did you build a validation set?"
For grading, a **stratified** 15% of the 413 training photos (about 62), so each grade keeps its
proportion. For segmentation, 6 of the 54 training photos. The official test sets are used only once at the end.

### C4. "Why stratify?"
Some grades are rare. A random 15% could contain almost none of them, making validation QWK
meaningless for those grades. Stratifying keeps the class mix the same as in training.

### C5. "The data is tiny. How did you cope?"
- ImageNet pretraining.
- Strong augmentation: any-angle rotation for grading, rotations and flips plus brightness and gamma for segmentation.
- For segmentation, many crops per photo: 1,000 different crops per epoch from 48 photos.
- Model selection on validation rather than training until the end.

### C6. "What about the class imbalance between grades?"
For the CE head there's an option for inverse-frequency class weights, plus label smoothing. I report
**macro-F1 and per-grade recall** so poor rare-grade performance is visible. Accuracy alone would hide it.

### C7. "What's the imbalance problem in segmentation?"
Lesion pixels are often under 0.1% of a crop. BCE alone can reach a low loss by predicting background
everywhere. I handle it three ways: lesion-centred crop sampling, a Dice term in the loss, and AUPR
rather than pixel accuracy or ROC-AUC for evaluation.

---

## Part D — Preprocessing

### D1. "What preprocessing did you do?"
1. A **field-of-view mask**: threshold the brightest channel, open to remove specks, keep the largest
   component and fill its holes.
2. **Crop** to the FOV.
3. Optional **CLAHE** on the lightness channel.
4. For grading, a **letterbox** resize to 512 that keeps the aspect ratio.

### D2. "Why fill holes in the FOV mask?"
Dark lesions such as haemorrhages inside the retina could fall below the brightness threshold and
leave holes. Filling the outer contour keeps the whole retina in the mask.

### D3. "Explain CLAHE."
Histogram equalisation spreads the brightness values out to increase contrast. Adaptive means it's done
per tile, here an 8 by 8 grid, so local contrast improves even in unevenly lit photos. Contrast-limited
means the histogram is clipped (clip limit 2) before equalising, so noise in flat regions isn't amplified.
Tiles are blended with bilinear interpolation to avoid block edges.

### D4. "Why apply CLAHE to the L channel of LAB?"
LAB separates lightness from colour. Equalising only L boosts contrast without changing hue, so red
haemorrhages stay red and yellow exudates stay yellow. Equalising R, G and B separately would distort colours.

### D5. "Did CLAHE help?"
That's one of my controlled experiments: the same model with and without CLAHE, for both grading and
segmentation. **[from RESULTS.md]** It usually helps faint lesions, but it can also amplify noise and
make microaneurysm false positives more likely, so I measured it rather than assuming.

### D6. "Why letterbox and not stretch?"
The cropped retina isn't exactly square. Stretching changes shapes, and lesion shape is informative.
Letterboxing keeps proportions and pads with black, which matches the existing black background.

---

## Part E — Grading model

### E1. "Why EfficientNet-B0 and ResNet-50?"
EfficientNet-B0 is accurate for its size (about 4M parameters), which suits a small dataset and fast
inference. ResNet-50 (about 23.5M) is the standard strong baseline. Comparing them shows whether a
bigger model helps with only 413 photos.

### E2. "Explain the ordinal head."
Instead of 5 independent classes, I use 4 outputs, where output k predicts P(grade > k). The training
target for grade 2 is [1, 1, 0, 0], trained with binary cross-entropy. At prediction time the grade is
the number of outputs above 0.5. This builds the ordering into the model: to predict 4 for a true 0,
it would have to get all four threshold questions wrong.

### E3. "What is the problem with plain cross-entropy here?"
Cross-entropy treats grades as unrelated categories: confusing 0 with 4 costs the same as 0 with 1.
The model gets no signal that 3 is "between" 2 and 4. Clinically, a far-off mistake is much worse.

### E4. "Can the ordinal outputs be inconsistent, e.g. P(>2) > P(>1)?"
Yes, with independent sigmoids they can. For prediction I count thresholds passed, which is robust
anyway. For per-grade probabilities I apply a cumulative minimum to force them non-increasing before
taking differences. CORAL solves this by design by sharing the weight vector across thresholds and
learning only separate biases; that would be a natural refinement.

### E5. "Other ways to handle ordinal labels?"
- **Regression:** predict a number and round it, as many Kaggle DR solutions did, tuning the rounding thresholds to maximise QWK.
- **CORAL or CORN** ordinal losses.
- **Cross-entropy with a QWK-aware loss.**
- **Soft labels** that put some probability on neighbouring grades.

### E6. "What augmentations for grading and why?"
- Rotation by any angle, because the retina is round and its orientation varies.
- Scale 0.95 to 1.1.
- Horizontal flip, since left and right eyes are mirror images.
- Brightness and contrast changes, because photos vary in exposure.

I avoided vertical flips beyond what rotation gives, and anything that changes colour strongly,
because colour distinguishes red lesions from yellow ones.

### E7. "Why label smoothing for the CE head?"
It replaces the one-hot target with 95% on the true class and the rest spread out. It reduces
over-confidence and over-fitting on a small dataset with some label noise. Grading is subjective.

### E8. "How was the model selected?"
By validation QWK after every epoch, with accuracy breaking ties. The test set is evaluated once.

### E9. "What is TTA for grading?"
I average the logits of the photo and its horizontal flip. It's a cheap way to reduce prediction variance.

### E10. "Why preprocess images once and cache them?"
Decoding a 12-megapixel JPEG and cropping it is slow. Doing it once for all 516 photos and keeping
the 512-pixel results in memory, about 400 MB, makes each epoch fast. Augmentation still runs every epoch on the cached images.

---

## Part F — Segmentation model

### F1. "Explain U-Net."
An encoder–decoder network for segmentation. The encoder downsamples to learn *what* is present; the
decoder upsamples back to full resolution to say *where*. **Skip connections** concatenate encoder
features at each resolution into the decoder, restoring the fine spatial detail lost in downsampling.
That's essential for lesions a few pixels wide.

### F2. "Why a ResNet-34 encoder?"
It's pretrained on ImageNet, so it starts with good features, which matters with 54 photos. It's also a
good size: deep enough for context, light enough for 512 crops with a batch of 8 on a T4. The whole
U-Net is about 24.4M parameters.

### F3. "Walk through the shapes."
512 → stem 256 (64 ch) → pool 128 → layer1 128 (64) → layer2 64 (128) → layer3 32 (256) → layer4 16 (512).
The decoder goes back up 32 → 64 → 128 → 256 → 512, concatenating the matching encoder features, and a
1×1 conv gives 4 logit maps of 512×512.

### F4. "Why nearest-neighbour upsampling + conv instead of transposed convolution?"
Transposed convolutions can produce checkerboard artefacts when kernel size and stride don't divide
evenly. Upsampling then convolving avoids that and works just as well.

### F5. "Why four sigmoid outputs instead of a softmax over 5 classes?"
It's multi-label: the lesion types can overlap or touch, and each has its own threshold and imbalance.
Independent sigmoids let each type be predicted and tuned on its own.

### F6. "Explain your loss."
BCE plus soft Dice. BCE gives a stable per-pixel gradient. Soft Dice is computed on probabilities per
lesion type over the whole batch, as (2·intersection + 1) / (sum of predictions + sum of targets + 1).
It directly rewards overlap and isn't swamped by the background. The +1 smoothing prevents division by
zero when a lesion type is absent from a batch.

### F7. "Why not just Dice?"
Pure Dice loss can be unstable early in training and has poor gradients when predictions are near zero.
BCE stabilises it. The combination is a widely used default in medical segmentation.

### F8. "Other losses for tiny objects?"
- **Focal loss:** down-weights easy pixels.
- **Tversky loss:** weights false negatives more than false positives, good when missing lesions is worse.
- **Weighted BCE.**
- **Boundary losses.**

For microaneurysms, Tversky or focal-Tversky would be my next experiment.

### F9. "Explain your crop sampling."
For 70% of crops I pick a lesion **type** present in the photo, then a random pixel of that type, and
centre the crop near it with a random offset of up to a third of the crop. The other 30% are random
crops inside the retina. Choosing the type first matters: if I picked a random lesion pixel, the types
with the most pixels (exudates, haemorrhages) would dominate and soft exudates would rarely be seen.
The 30% random crops teach the model normal anatomy, which reduces false positives.

### F10. "Why train on crops but evaluate on full photos?"
Training on crops is necessary for memory and for oversampling lesions. But the clinically relevant
output is the whole photo, so validation and test use a sliding window over the full 4288×2848 image.
Model selection is done on full validation photos too, so it reflects real use.

### F11. "Explain your sliding window."
A 512 window with 128 pixels of overlap, so the stride is 384. The last row and column are flush with
the image edge. Each tile's prediction is weighted: the weight ramps up linearly from the tile edge over
128 pixels and is flat in the middle. Overlapping predictions are combined as a weighted average. The
reason is that CNN predictions are worse near tile borders because of missing context and padding, so
I trust each tile most where its context is complete. This removes visible seams.

### F12. "How did you choose thresholds?"
Per lesion type, on the 6 validation photos: I tried 0.05 to 0.95 in steps of 0.05 and kept the threshold
with the best Dice. Lesion types differ; tiny, uncertain microaneurysms usually need a lower threshold
than large exudates. Thresholds are never chosen on test data.

### F13. "How long does inference take per photo?"
**[from RESULTS.md, `test_seconds_per_image`]** One full 4288 × 2848 photo is 8 rows × 11 columns =
88 tiles of 512 pixels (stride 384, plus a final row and column flush with the edge), run in batches of 8,
and twice as many forward passes with flip TTA.

---

## Part G — Quantification and detection

### G1. "What is connected-component analysis?"
It labels groups of touching foreground pixels as separate objects. With 8-connectivity, diagonal
neighbours count as touching. Each component becomes one lesion with its area, bounding box and centroid.

### G2. "Why minimum areas?"
To remove isolated noise pixels, which would otherwise inflate lesion counts. The minimums depend on
type: 3 pixels for microaneurysms (they are genuinely tiny), 20 for soft exudates.

### G3. "What measurements do you produce?"
Per photo and lesion type: count, total area, mean area and the percentage of the retina covered. The
same measurements from the ground truth sit side by side in a CSV, and I report the correlation
between predicted and true area and count across the test photos.

### G4. "Why percentage of the retina instead of pixels?"
It's normalised by the visible retina area (the FOV), so photos with different crops or field sizes
are comparable. True physical size in mm² would need camera calibration.

### G5. "How do you match predicted and true lesions?"
Both masks are dilated by 2 pixels. A ground-truth lesion is **found** if a dilated prediction overlaps
it; a predicted lesion is **correct** if it overlaps a dilated ground-truth lesion. That gives lesion
sensitivity (found over all true) and precision (correct over all predicted). The tolerance avoids
penalising one-pixel boundary disagreements on tiny lesions.

### G6. "Why lesion-level metrics in addition to Dice?"
Dice is dominated by large lesions: one big exudate can give a good Dice while ten missed microaneurysms
barely affect it. Clinically, the count of microaneurysms matters for grading. Lesion-level sensitivity
treats each lesion equally.

### G7. "How did you make it fast?"
- Matching uses `np.unique` over label images rather than a Python loop per lesion.
- All four lesion masks are packed into one byte per pixel.
- AUPR uses histograms instead of storing hundreds of millions of probabilities.

---

## Part H — Evaluation

### H1. "Explain quadratic weighted kappa."
It measures agreement between two graders, corrected for chance, penalising disagreements by the squared
distance. You build the confusion matrix O and the chance-expected matrix E from the row and column
totals, and use weights w = (i−j)²/(K−1)². QWK = 1 − Σ w·O / Σ w·E. 1 is perfect, 0 is chance level.
Predicting 4 for a true 0 costs 16 times more than predicting 1.

### H2. "Why QWK and not accuracy?"
Accuracy treats every mistake the same and is dominated by the common grades. QWK respects the order
and is the standard metric for DR grading (Kaggle EyePACS, APTOS, IDRiD).

### H3. "What is referable-DR sensitivity and why report it?"
Treat grade 2 or above as positive. Sensitivity is the share of referable patients who are flagged. In
screening, this is the decision that matters, and missing a referable patient is the costly error.
Guidelines often ask for at least 80–90% sensitivity. **[from RESULTS.md]**

### H4. "Explain AUPR and why IDRiD uses it."
The precision–recall curve plots precision against recall as the threshold varies; AUPR is its area.
With extreme imbalance, ROC-AUC looks excellent because the false-positive *rate* stays tiny among
millions of background pixels, even when false positives outnumber true lesions. Precision directly
shows that, so AUPR is the honest metric. Its chance level equals the positive fraction, which is tiny here.

### H5. "How did you compute AUPR without storing all pixels?"
For each lesion type I keep two 1000-bin histograms of predicted probability, one for lesion pixels and
one for background. Cumulative sums from the top bin down give TP and FP at every threshold, so I get
precision and recall, and AUPR as the step-wise sum of recall increments times precision, the same
definition as average precision. Dice and IoU at any threshold come from the same histograms.
It's exact up to the 0.001 bin width.

### H6. "Is your Dice per image or pooled?"
Pooled: TP, FP and FN are summed over all test pixels before computing Dice. Per-image Dice is
undefined or unstable when a photo has no lesion of that type, which happens often for soft exudates.
Pooling is closer to the official AUPR protocol.

### H7. "How do your results compare to the literature?"
The IDRiD challenge winners reached AUPR of roughly MA 0.50, HE 0.65, EX 0.89 and SE 0.70 on the test
set. My results **[from RESULTS.md]** should be read against those, and against the fact that the
winners used ensembles and heavier models. Microaneurysms are the hardest class for every method.

### H8. "What are the error sources?"
- False microaneurysms at vessel crossings and in dark noise.
- False exudates at the optic disc and at light reflections, which are common in young patients.
- Missed faint microaneurysms.
- Boundary disagreement on fuzzy soft exudates.
- Annotation noise in the ground truth itself.

---

## Part I — Engineering and reproducibility

### I1. "How did you make the code robust to different dataset layouts?"
The indexer searches by file-name patterns rather than fixed paths: three-digit names under a grading
folder are grading photos, two-digit names under a segmentation folder are segmentation photos, and
names like `IDRiD_01_MA.tif` are masks. The split comes from the folder name. It prints counts at the
start, so a wrong dataset is obvious. It also handles the official CSV's trailing-space header and byte-order mark.

### I2. "How do you test it?"
A smoke test builds a synthetic dataset with the exact IDRiD folder structure and file names: fake
fundus photos with drawn lesions and masks, some photos without soft-exudate masks as in the real data.
It checks the indexer counts, that QWK of a perfect grading is 1 and AUPR of perfect separation is 1,
then trains both heads and the segmenter for 2 epochs and builds the report. It runs in about 2 minutes on CPU.

### I3. "How is memory handled for full-resolution photos?"
- Lesion masks are packed as bits in one `uint8` image.
- Lesion pixel coordinates are subsampled to at most 20,000 per type.
- Training uses crops.
- Inference runs tile batches and accumulates into one float array per type.
- Metrics use histograms.

### I4. "Mixed precision?"
Yes, on GPU, with `autocast` and `GradScaler`. The loss is computed in float32 for numerical safety.

### I5. "How would you deploy this for screening?"
Two outputs: a referable/non-referable decision with a tuned high-sensitivity threshold, and a lesion
overlay with counts for the clinician. It would need:
- an image-quality check first, since ungradable photos are common in screening;
- export to ONNX or TensorRT, and maybe a smaller model for camera-side or edge devices;
- validation on local cameras and populations;
- monitoring for drift;
- regulatory approval.

---

## Part J — Fundamentals they may ask

### J1. "Transfer learning: why does it work and when doesn't it?"
Lower layers learn generic edges and textures that transfer across domains, so pretrained weights give
a strong start, which is crucial with small data. It works less well when the target domain is very
different; then domain-specific pretraining helps more, for example self-supervised pretraining on
large fundus collections (RETFound is an example).

### J2. "Batch size 8 for segmentation: problems with BatchNorm?"
Small batches give noisy batch statistics. 8 crops of 512 is usually acceptable. Alternatives are
GroupNorm, freezing the encoder's BatchNorm statistics, or gradient accumulation.

### J3. "What is overfitting and how did you watch for it?"
The model memorises training data and stops generalising. I watch validation QWK and validation AUPR
over epochs and keep the best checkpoint, rather than the last one. Pretraining, augmentation, weight
decay, dropout in the grading head and label smoothing all reduce it.

### J4. "Precision vs recall in medical screening?"
Missing disease (low recall) is usually worse than a false alarm, so screening operates at high
sensitivity. But too many false alarms overload specialists, so precision can't be ignored. The
operating point is set with clinicians.

### J5. "What is Grad-CAM and how would you use it here?"
It weights the last convolutional feature maps by the gradient of a class score and produces a coarse
heatmap of where the model looked. For the grader, I'd check it focuses on lesions rather than artefacts
like the image border, camera text or the optic disc. It's a sanity check, not proof.

### J6. "Cosine schedule with warm-up?"
Warm-up increases the learning rate linearly at the start (here over one epoch) to avoid unstable steps
when the new head is random. Cosine decay then lowers the rate smoothly to zero, which helps the model converge.

### J7. "IoU vs Dice relationship?"
Dice = 2·IoU / (1 + IoU). Same ranking; Dice is always at least IoU.

---

## Part K — Behavioural and follow-up

### K1. "What would you do with more time?"
1. Feed the lesion counts or maps into the grader, or build a multi-task model, so grading can use microaneurysms that are invisible at 512 px.
2. Pretrain or train the grader on a much larger dataset (EyePACS, APTOS), then test on IDRiD.
3. 5-fold cross-validation on the segmentation set for more reliable estimates.
4. Tversky or focal loss and a higher-resolution decoder for microaneurysms.
5. An image-quality classifier.
6. Calibration and a screening operating point.

### K2. "What did you learn?"
Resolution decisions matter more than architecture for tiny objects. The choice of metric (AUPR,
lesion-level) changes what "good" means. And with small data, careful validation and honest reporting
matter more than squeezing out a number.

### K3. "Biggest limitation?"
One camera, one clinic, 54 segmentation photos and no external test set, so I can't claim it
generalises. The grader also can't see microaneurysms at 512 pixels.

### K4. "How is this relevant to AIRA Matrix?"
The same problems appear in their products: very large images, tiny targets, class imbalance, colour
and acquisition variation, the need for both detection and quantification, and evaluation that
reflects clinical use. Both my projects tackle these, one in pathology and one in ophthalmology.

---

## Part L — Rapid-fire

| Question | Answer |
|---|---|
| Dataset? | IDRiD: grading 413/103, segmentation 54/27 |
| Photo size? | 4288 × 2848 |
| Lesion types? | MA, HE, EX, SE |
| Grades? | 0–4; referable = grade ≥ 2 |
| Grading input? | FOV crop, optional CLAHE, letterbox 512 |
| Grading models? | EfficientNet-B0 (~4M), ResNet-50 (~23.5M) |
| Heads? | CE (5 logits) vs ordinal (4 logits, P(y > k)) |
| Grading metric? | quadratic weighted kappa |
| Grading training? | AdamW 3e-4, 30 epochs, batch 16, warm-up + cosine |
| Validation? | stratified 15% (grading), 6 photos (segmentation) |
| Segmentation model? | U-Net + ResNet-34 encoder (~24.4M) |
| Crop size / sampling? | 512 at full resolution, 70% lesion-centred |
| Loss? | BCE + soft Dice |
| Inference? | sliding window 512, overlap 128, centre-weighted blending, flip TTA |
| Thresholds? | per lesion type, best Dice on validation |
| Segmentation metrics? | AUPR (official), Dice, IoU, lesion sensitivity/precision |
| AUPR computation? | 1000-bin histograms |
| Quantification? | connected components: count, area, % of retina |
| Min lesion areas? | MA 3, HE 10, EX 5, SE 20 px |
| Matching tolerance? | 2 px |
| Published best AUPR? | MA ≈ 0.50, HE ≈ 0.65, EX ≈ 0.89, SE ≈ 0.70 |
