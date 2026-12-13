# DSCI 552 &mdash; Final Project: Transfer Learning for Image Classification

| **Name** | Khush Gaurang Patel |
| **GitHub Username** | khushpatel16 |
| **USC ID** | 9376336338 |

---

## 1. Project Overview

Transfer-learning image classification as laid out in the final
project brief (Section 1, sub-parts (a)&mdash;(c)):

- **1(a) Problem statement.**  *"We are trying to build a classifier
  that distinguishes images of seven scenes"*: `buildings`, `desert`,
  `forest`, `glacier`, `mountain`, `sea`, `street`.

- **1(b) Data exploration & pre-processing.**
  1. **Exploration.**  Class balance, random sample images, a survey of
     raw image sizes, and an **MD5 duplicate audit** of the training and
     test folders.
  2. **De-duplication.**  114 training images are removed: 32 that also
     appear in the test set (leakage), 20 that appear in two training
     classes with conflicting labels, and 62 redundant same-class copies.
     The official test set is never modified.
  3. **Splits.**  `seg_test/` is the **test set** as given.  From the
     de-duplicated `seg_train/` pool a **randomly selected, stratified
     20 % of each class** becomes the **validation set**
     (`train_test_split(..., stratify=y)`), and the remaining 80 % is the
     training set.
  4. **Resize.**  Images are not all the same size, so inside a
     `tf.data` pipeline every image is resized (bilinear, anti-aliased)
     to the native 150 &times; 150, upsampled to 256 &times; 256, then
     random-cropped (train) or centre-cropped (val / test) to the
     224 &times; 224 input shared by all four backbones.
  5. **One-hot labels** via `tf.one_hot(...)` inside the pipeline, as
     `categorical_crossentropy` expects.

- **1(c) Transfer learning.**
  1. **Four ImageNet-pre-trained backbones as frozen feature
     extractors**: `ResNet50`, `ResNet101` (the brief says *ResNet100*,
     which is not a Keras Applications model; ResNet101 is the closest
     match), `EfficientNetB0`, and `VGG16`.  Each is loaded with
     `include_top=False, weights="imagenet"` and set to
     `trainable=False`; `GlobalAveragePooling2D` turns the last
     convolutional map into the penultimate-layer feature vector.
  2. **Augmentation (empirical regularisation).**  All six requested
     augmentations are applied to training images only: **crop** in the
     `tf.data` pipeline, and **flip, rotation, zoom, translation,
     contrast** as Keras preprocessing layers at the front of every
     model.  Settings suit natural scenes: horizontal flips only, ±18°
     rotations, reflected borders.
  3. **Head.**  BatchNorm &rarr; Dropout(0.2) &rarr; Dense(256, ReLU,
     $L_2 = 10^{-4}$) &rarr; BatchNorm &rarr; Dropout(0.2) &rarr;
     Dense(7, softmax, $L_2 = 10^{-4}$).  **ADAM** ($10^{-3}$),
     **categorical cross-entropy**, batch size **32** (the brief
     suggests 5 but allows any size).
  4. **Training.**  Up to **50 epochs** per backbone with
     **early stopping** on validation loss (patience 10).  The weights with the
     lowest validation loss are kept (`EarlyStopping(restore_best_weights=True)`)
     and saved (`ModelCheckpoint(save_best_only=True)`).
     `ReduceLROnPlateau` halves the learning rate after 3 epochs without
     improvement.  Training and validation **loss** and
     **classification error** are plotted against epochs.
  5. **Metrics.**  Macro-averaged **Precision, Recall, F1** and
     one-vs-rest **ROC-AUC** on the training, validation and test sets
     for every backbone, per-class reports, confusion matrices, and a
     **paired bootstrap** (2 000 test-set resamples) to decide whether
     the best backbone *clearly* outperforms the others.

---

## 2. Directory Structure

```
.                                    # repository root
├── data/
│   ├── seg_train/                   # training images, one folder per class (16 034 images)
│   │   ├── buildings/               # 2 191  (Intel scenes, 150 x 150 .jpg)
│   │   ├── desert/                  # 2 000  (web photos, mixed sizes, "Desert-Train (n).jpeg")
│   │   ├── forest/                  # 2 271
│   │   ├── glacier/                 # 2 404
│   │   ├── mountain/                # 2 512
│   │   ├── sea/                     # 2 274
│   │   └── street/                  # 2 382
│   └── seg_test/                    # test images, same 7 folders (3 400 images)
│       ├── buildings/               #   437
│       ├── desert/                  #   400  ("Desert-Test (n).jpeg")
│       ├── forest/                  #   474
│       ├── glacier/                 #   553
│       ├── mountain/                #   525
│       ├── sea/                     #   510
│       └── street/                  #   501
├── notebook/
│   ├── Patel_Khush_FinalProject.ipynb          # main project notebook
│   └── checkpoints/                 # best_<backbone>.weights.h5 + history_<backbone>.json (created at run time, git-ignored)
├── Final Project.pdf                # project brief
├── README.md                        # this file
├── requirements.txt                 # Python dependencies
└── .gitignore
```

---

## 3. Dataset

- **Six classes from the Intel Image Classification scene data set**
  (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`): RGB
  photos, more than 99 % of them 150 &times; 150, with a few dozen shorter
  crops (150 &times; 72 &hellip; 150 &times; 149).
- **`desert`** comes from a separate, web-scraped source: `.jpeg` files
  from 133 to 517 px wide and 97 to 347 px tall in many aspect ratios,
  none of them 150 &times; 150 (261 distinct sizes in 2 400 images).  Because only one class has this resolution and
  compression signature, a model could learn it as a shortcut.  The
  notebook harmonises every image to 150 &times; 150 before upsampling to
  reduce this, and treats near-perfect `desert` scores with caution.
- **Balance.**  Nearly balanced: 2 000 (`desert`) to 2 512 (`mountain`)
  training images per class, a ratio of about 1.26 : 1.  No class weights are
  used; all metrics are macro-averaged anyway.
- **Duplicates.**  The MD5 audit finds 28 images shared by `seg_train` and
  `seg_test` (3 of them with a *different* label in each, e.g.
  `mountain` vs. `glacier`), 10 groups of identical training images with
  conflicting labels, and 61 groups of same-class copies (mostly in
  `desert`).  The test set has no internal duplicates.
- **Final split sizes.**  15 920 de-duplicated training-pool images,
  split per class into about **12 736 train / 3 184 validation**, plus
  **3 400 test** images.

---

## 4. Environment and How to Run

The notebook targets **Python 3.9&ndash;3.12** with **TensorFlow 2.16.2**
(Keras 3).  TensorFlow 2.16.2 has no wheels for Python 3.13+, so create
the environment with a supported interpreter.  From the repository root:

```bash
python3.12 -m venv .venv            # any Python 3.9 - 3.12
source .venv/bin/activate
pip install -r requirements.txt
```

| Package | Pinned / minimum version |
| ------- | ------------------------ |
| numpy | 1.24+, < 2.0 (TensorFlow 2.16 is built against NumPy 1.x) |
| pandas | 2.0+ |
| matplotlib | 3.7+ |
| seaborn | 0.13+ |
| scikit-learn | 1.3+ |
| Pillow | 10.0+ |
| **tensorflow** | **2.16.2** (pinned) |
| **tensorflow-metal** *(Apple Silicon only)* | **1.2.0** (pinned) |
| jupyter / notebook / ipykernel | 1.0+ / 7.0+ / 6.0+ |
| jinja2 | 3.1+ (pandas table highlighting) |

Launch Jupyter and open the main notebook:

```bash
jupyter notebook notebook/Patel_Khush_FinalProject.ipynb
```

Then run **Run &rarr; Run All Cells**.  Data is read through the
relative paths `../data/seg_train` and `../data/seg_test`, so the folder
layout above is all that is needed.

**Run-time switches** (setup cell at the top of the notebook):

| Flag | Default | Effect |
| ---- | ------- | ------ |
| `MAX_EPOCHS` | `50` | upper bound on epochs per backbone (early stopping usually ends sooner) |
| `PATIENCE` | `10` | early-stopping patience on validation loss |
| `RUN_SMOKE_TEST` | `True` | 1-epoch sanity run on 40 images per class before real training |
| `FORCE_RETRAIN` | `False` | if `checkpoints/best_<name>.weights.h5` and `history_<name>.json` exist, reload them instead of retraining |

Because of `FORCE_RETRAIN = False`, only the first full run trains the
four networks.  Later runs reload the best weights and histories and
regenerate every plot and metric in a few minutes.

**Apple Silicon note.**  The `tensorflow==2.16.2` + `tensorflow-metal==1.2.0`
pair in `requirements.txt` is the combination known to work with the
Metal GPU plug-in; the marker installs `tensorflow-metal` only on
macOS/arm64.  Check that the GPU is visible with:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# expected: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

---

## 5. Notebook Walkthrough

### 1(a) &mdash; Problem statement

Seven-class natural-scene classification.  The intro cell lists the
classes, explains that `desert` comes from a different source than the
six Intel classes, and gives a roadmap that follows the brief's numbering.

### 1(b) &mdash; Data exploration

- Grouped bar chart of train / test images per class.
- A grid of random training images per class, captioned with raw size.
- Raw-size survey: per-class table (distinct sizes, % 150 &times; 150,
  min / max width and height) and a width-vs-height scatter that
  shows how `desert` differs from the other six classes.
- MD5 audit of every image, with the de-duplication policy applied to
  the training pool and a gallery of identical images that carry
  conflicting labels.

### 1(b)(i) &mdash; Splits and one-hot labels

`seg_test/` is the test set.  The de-duplicated training pool is split
with `train_test_split(test_size=0.20, stratify=y, random_state=42)`
into training and validation sets.  The notebook prints the per-class
split table and an example of the one-hot encoding.

### 1(b)(ii) &mdash; Resize to a common canvas

`decode_and_harmonise` decodes each file and resizes it to 150 &times; 150
`uint8`; this result is **cached in memory**, so JPEG decoding happens
once rather than every epoch.  `to_model_input` then upsamples to
256 &times; 256 and takes a random (train) or centre (val / test /
train-evaluation) 224 &times; 224 crop.  Resizing is used instead of
zero-padding because padding the non-square `desert` photos would add
black borders to one class only.

### 1(c)(i) &mdash; Frozen feature extractors

`BACKBONES = {ResNet50, ResNet101, EfficientNetB0, VGG16}`, each paired
with its own `preprocess_input`.  The notebook prints each backbone's
size and pooled feature dimension (2 048 / 2 048 / 1 280 / 512).

### 1(c)(ii) &mdash; Augmentation

`build_augmentation()` = `RandomFlip("horizontal")`,
`RandomRotation(0.05)`, `RandomZoom(0.15)`, `RandomTranslation(0.10)`,
`RandomContrast(0.20)`, with `fill_mode="reflect"` where relevant.
Together with the pipeline's random crop, this covers all six requested
augmentations.  A preview grid shows one input image and seven
augmented versions of it.

### 1(c)(iii) &mdash; Head, optimiser, loss

```
Input (224 x 224 x 3, raw pixels)
  ->  build_augmentation()                (training only)
  ->  preprocess_input                    (per backbone)
  ->  frozen backbone (include_top=False, weights="imagenet", trainable=False)
  ->  GlobalAveragePooling2D              (penultimate-layer features)
  ->  BatchNormalization -> Dropout(0.20)
  ->  Dense(256, relu, l2(1e-4))
  ->  BatchNormalization -> Dropout(0.20)
  ->  Dense(7, softmax, l2(1e-4))
```

Compiled with `Adam(1e-3)` and `categorical_crossentropy`.  The model
summary confirms that the backbone has 0 trainable parameters.  The
head has about 531 k trainable parameters for the ResNets, 333 k for
EfficientNetB0 and 135 k for VGG16.

### 1(c)(iv) &mdash; Training with early stopping

A smoke test runs first (1 epoch, 40 images per class).  Then the main
loop trains each backbone with `ModelCheckpoint` + `EarlyStopping` +
`ReduceLROnPlateau`, saves its history to JSON, and prints the best epoch
with its training / validation loss and accuracy.  `plot_history` draws a
2 &times; 4 grid: cross-entropy loss (top) and classification error
$1-\text{accuracy}$ (bottom), training vs. validation, with the
best-validation-loss epoch marked.

### 1(c)(v) &mdash; Metrics and comparison

`evaluate_model` predicts on an un-shuffled dataset and returns macro
Precision / Recall / F1, macro one-vs-rest AUC and accuracy.
Training-set metrics are computed on centre-cropped, un-augmented
training images, so the three splits are measured the same way.  The
notebook shows:

- the full `metrics_df` table (4 models &times; 3 splits);
- a highlighted test-set head-to-head and per-metric train / val / test pivots;
- a `classification_report` per backbone and four test confusion
  matrices, plus a table of the most frequent confusions;
- a test macro-F1 leaderboard, a paired bootstrap of the leader against
  each other model, and an auto-generated **verdict** on whether one
  model clearly outperforms the rest.

### Results

Full run: up to 50 epochs per backbone on an Apple M4 Max with
`tensorflow-metal`, 123 minutes of training in total.

| Backbone | Epochs trained | Best epoch | Train time |
| :-- | --: | --: | --: |
| ResNet50 | 50 | 50 | 29.0 min |
| ResNet101 | 50 | 48 | 44.4 min |
| EfficientNetB0 | 50 | 44 | 24.0 min |
| VGG16 | 40 (early stop) | 30 | 25.8 min |

**Test set (3 400 images), macro averages:**

| Rank | Model | Precision | Recall | **F1** | AUC | Accuracy |
| :--: | :---- | --------: | -----: | -----: | --: | -------: |
| 1 | **ResNet50** | **0.9384** | **0.9381** | **0.9382** | **0.9955** | **0.9356** |
| 2 | ResNet101 | 0.9371 | 0.9360 | 0.9363 | 0.9954 | 0.9335 |
| 3 | EfficientNetB0 | 0.9242 | 0.9217 | 0.9226 | 0.9944 | 0.9203 |
| 4 | VGG16 | 0.9101 | 0.9049 | 0.9065 | 0.9912 | 0.9047 |

**Macro-F1 on train / validation / test:**

| Model | Train | Val | Test |
| :-- | --: | --: | --: |
| ResNet50 | 0.9557 | 0.9348 | 0.9382 |
| ResNet101 | 0.9546 | 0.9280 | 0.9363 |
| EfficientNetB0 | 0.9476 | 0.9220 | 0.9226 |
| VGG16 | 0.9206 | 0.9082 | 0.9065 |

The notebook has the full train / val / test tables for precision,
recall and AUC as well.

**Is there a model that clearly outperforms the others?  Not a single
one.**  ResNet50 ranks first on every test metric, but a paired
bootstrap (2 000 test-set resamples) puts its macro-F1 lead over ResNet101
at +0.19 pp with a 95 % interval of [&minus;0.41, +0.81] pp, so the two
ResNets are **statistically tied**.  Both **clearly outperform**
EfficientNetB0 (ResNet50 +1.56 pp, 95 % CI [0.81, 2.33]) and VGG16
(+3.16 pp, 95 % CI [2.41, 3.96]).  The validation set gives the same
ranking.

**Observations:**

- Richer frozen features help: the 2 048-d ResNet features beat
  EfficientNetB0's 1 280-d and VGG16's 512-d features.
- Little over-fitting: train-to-test macro-F1 gaps are 1&ndash;2.5 pp,
  and validation and test agree closely.
- The errors are semantic.  Summed over the four models, the most frequent
  confusions are `mountain` &harr; `glacier` (231 + 227) and
  `buildings` &harr; `street` (133 + 93).  `glacier` and `mountain` are
  the weakest classes (F1 0.84&ndash;0.88) and `forest` the easiest
  (F1 &asymp; 0.99).  Several of these errors match the label conflicts
  found by the duplicate audit.
- `desert` recall is 0.86&ndash;0.97, and its misses go to `sea` and
  `mountain`.  That is a content-based error pattern rather than a
  resolution shortcut, so the 150 &times; 150 harmonisation appears to
  have worked.

---

## 6. Plots Generated by the Notebook

- **1(b)**: grouped bar chart of images per class (train vs. test);
  random-sample grid per class; raw width-vs-height scatter (desert vs.
  other classes); gallery of conflicting-label duplicates.
- **1(c)(ii)**: 2 &times; 4 augmentation preview.
- **1(c)(iv)**: 2 &times; 4 training curves (loss and classification
  error, training vs. validation, best epoch marked).
- **1(c)(v)**: 1 &times; 4 grid of test confusion matrices.

---

## 7. Adherence to Course Submission Rules

- Data is read through **relative paths** (`../data/seg_train`,
  `../data/seg_test`) with `pathlib.Path`; no absolute paths.
- Library imports are grouped at the top of the notebook (the four
  Keras Applications imports sit next to the `BACKBONES` dictionary for
  readability).
- Every sub-question has its own markdown header (`### 1(b)(i)`,
  `### 1(c)(v)`, &hellip;) followed by an **Answer / Result** summary.
- Seeds for `random`, `numpy`, `tensorflow` and `PYTHONHASHSEED` are set
  at the top; the validation split and bootstrap are seeded.
- The file name follows the `Lastname_Firstname_<Assignment>.ipynb`
  rule: `Patel_Khush_FinalProject.ipynb`.
- Checkpoints and histories are written to `notebook/checkpoints/`,
  which `.gitignore` excludes.

---

## 8. AI Assistance Statement

I used the **Cursor IDE with Claude (Anthropic)** as a pair-programming
assistant, mainly to write the data-audit cells (image-size survey,
MD5 duplicate / leakage check), the loader with the stratified 20 %
validation split, the cached `tf.data` pipelines with per-model
`preprocess_input`, the reusable `build_transfer_model` factory that
plugs any Keras Applications backbone into the same custom head
(BatchNorm &rarr; Dropout &rarr; Dense-ReLU with $L_2$ &rarr;
BatchNorm &rarr; Dropout &rarr; Dense-softmax), and the
`evaluate_model` / paired-bootstrap helpers.  All modelling choices
(backbone list, augmentation policy, $L_2$ / dropout / batch-norm
placement, learning-rate schedule, early-stopping patience,
de-duplication policy, ResNet101 as the substitute for the non-existent
*ResNet100*) and the interpretation of the training curves and final
metrics are my own.  A shorter version of this disclosure is the second
cell of the notebook.

---

## 9. Sources and Further Reading

**Course & dataset**

- DSCI 552 lecture notes and the Final Project problem statement (USC).
- *Intel Image Classification* (scene images of buildings, forest,
  glacier, mountain, sea, street), Kaggle, originally released for an
  Analytics Vidhya / Intel challenge.

**Textbooks / papers**

- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press,
  chapters 7 (regularisation) and 9 (convolutional networks).
- K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image
  Recognition*, CVPR 2016 (ResNet).
- M. Tan, Q. V. Le, *EfficientNet: Rethinking Model Scaling for
  Convolutional Neural Networks*, ICML 2019.
- K. Simonyan, A. Zisserman, *Very Deep Convolutional Networks for
  Large-Scale Image Recognition*, ICLR 2015 (VGG).
- J. Yosinski, J. Clune, Y. Bengio, H. Lipson, *How transferable are
  features in deep neural networks?*, NeurIPS 2014.
- S. Ioffe, C. Szegedy, *Batch Normalization: Accelerating Deep
  Network Training by Reducing Internal Covariate Shift*, ICML 2015.
- B. Efron, R. Tibshirani, *An Introduction to the Bootstrap*, Chapman
  & Hall, 1993 (paired bootstrap comparison).

**Software / documentation**

- Keras Applications: https://keras.io/api/applications/
- `tf.keras.applications` (`ResNet50`, `ResNet101`, `EfficientNetB0`,
  `VGG16`): https://www.tensorflow.org/api_docs/python/tf/keras/applications
- `tf.data` guide: https://www.tensorflow.org/guide/data
- Keras image-augmentation layers:
  https://keras.io/api/layers/preprocessing_layers/image_augmentation/
- Keras callbacks (`EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`):
  https://keras.io/api/callbacks/
- scikit-learn model evaluation (`precision_score`, `recall_score`,
  `f1_score`, `roc_auc_score`, `classification_report`,
  `confusion_matrix`): https://scikit-learn.org/stable/modules/model_evaluation.html
- Transfer learning guide cited in the brief:
  https://builtin.com/data-science/transfer-learning
