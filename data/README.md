# Data — Vehicle Image Module (Mohamed Abdelhak)

This file documents the **actual** image datasets used by the image component, their
verified contents, and the processed outputs. Everything below was measured on
2026-11-13 with `scripts/inspect_dataset.py` and `scripts/prepare_image_data.py`.
Raw and processed data are **not committed** (see `.gitignore`); only this README is.

---

## 1. Raw dataset locations

```text
data/raw/vehicle_images/
├── CarDD_release/
│   ├── CarDD_COCO/                     # used by this project (COCO annotations)
│   │   ├── annotations/
│   │   │   ├── instances_train2017.json
│   │   │   ├── instances_val2017.json
│   │   │   ├── instances_test2017.json
│   │   │   └── image_info.xlsx
│   │   ├── train2017/                  # 2816 images
│   │   ├── val2017/                    #  810 images
│   │   └── test2017/                   #  374 images
│   └── CarDD_SOD/                      # not used (saliency/segmentation release)
└── Car parts and car damages dataset/
    ├── Car parts dataset/              # ⚠ actually contains DAMAGE annotations
    │   ├── meta.json
    │   └── File1/
    │       ├── ann/                    # 814 Supervisely JSON files
    │       ├── img/                    # 814 images
    │       ├── masks_human/            # auxiliary masks (excluded from counts)
    │       └── masks_machine/          # auxiliary masks (excluded from counts)
    └── Car damages dataset/            # ⚠ actually contains PART annotations
        ├── meta.json
        └── File1/
            ├── ann/                    # 998 Supervisely JSON files
            ├── img/                    # 998 images
            ├── masks_human/
            └── masks_machine/
```

> **The two folder names are inverted.** This was verified from the annotation class
> names, not assumed: `Car parts dataset` declares `Dent`, `Scratch`, `Cracked`,
> `Broken part`, `Missing part`, `Paint chip`, `Flaking`, `Corrosion` (damage classes),
> while `Car damages dataset` declares `Front-door`, `Hood`, `Fender`, `Headlight`, …
> (part classes). All code decides "part vs damage" from **class names**
> (`src/config.py`), and the inspection report prints a warning for this contradiction.
> If a class is ever misclassified, fix it with `CATEGORY_KIND_OVERRIDES` in `src/config.py`.

### Sources

| Dataset | Official source | Role in this project |
|---|---|---|
| CarDD (Car Damage Detection) | <https://cardd-ustc.github.io/> | Primary damage detector (6 classes) and CNN baseline |
| Car Parts and Car Damages (Humans in the Loop) | <https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/> | Optional part detector (21 classes) + extra damage data (8 classes) |

Neither downloaded copy ships a `LICENSE` file. The Humans in the Loop page describes
the part/damage dataset as **CC0 1.0**; check CarDD's terms on its official page.
Always check the official pages before redistributing images, and do not commit the
raw data to Git.

---

## 2. Verified dataset facts

These numbers come from `reports/results/metrics/*_inspection.{md,json}`.

### 2.1 CarDD COCO

| Property | Measured value |
|---|---|
| Images on disk | **4000** |
| Annotations | **8740** |
| Annotation format | COCO JSON (`bbox` + polygon `segmentation`) |
| Classes | **6** damage types |
| Official split | train **2816** / val **810** / test **374** |
| Corrupted images | 0 |
| Exact / near duplicates | 0 / 0 |
| Image sizes | width 562–1000 (median 1000), height 333–1000 (median 667) |
| Severity labels | **none found** |

Per-class annotation totals:

| Class | Annotations |
|---|---:|
| scratch | 3595 |
| dent | 2543 |
| crack | 898 |
| lamp broken | 704 |
| glass shatter | 681 |
| tire flat | 319 |

The official CarDD split is preserved; no re-splitting is done for CarDD.

### 2.2 Car Parts / Car Damages (Supervisely)

| Property | Measured value |
|---|---|
| Vehicle photographs on disk | **1812** (998 part-annotated + 814 damage-annotated) |
| Total polygons | **24851** (15767 part + 9084 damage) |
| Annotation format | Supervisely JSON, polygon geometry |
| Part classes | **21** |
| Damage classes | **8** |
| Images present in **both** packages | **441** (byte-identical) |
| Corrupted images | 0 |
| Near duplicates | 0 |
| Image sizes | width 487–1122 (median 714.5), height 280–690 (median 479) |
| Severity labels | **none found** |

Part classes (15 767 polygons):

`Back-bumper, Back-door, Back-wheel, Back-window, Back-windshield, Fender,
Front-bumper, Front-door, Front-wheel, Front-window, Grille, Headlight, Hood,
License-plate, Mirror, Quarter-panel, Rocker-panel, Roof, Tail-light, Trunk,
Windshield`

Damage classes (9084 polygons):

`Broken part, Corrosion, Cracked, Dent, Flaking, Missing part, Paint chip, Scratch`

Notes:

* The 441 paired images are **not** a separate "paired" folder — they are files with
  the same name and identical bytes in both packages. They are kept in the same
  train/val/test split (see `data/processed/images/paired_images.json`).
* 2 degenerate annotations in the damage package were drawn as lines (zero area) and
  are skipped when converting to YOLO; this is why 9084 polygons become 9082 boxes.
* There is no severity annotation of any kind (no class, field, or tag). Severity is
  therefore returned as `"unknown"` by the inference code.

---

## 3. Processed outputs

Generated by `scripts/prepare_image_data.py` into `data/processed/images/`
(git-ignored). Images are **symlinked** by default to avoid duplicating ~9 GB;
pass `--copy` if the tree must be portable.

```text
data/processed/images/
├── manifest.json                 # combined summary of all datasets
├── paired_images.json            # the 441 paired images + their shared split
├── cardd/
│   ├── data.yaml                 # Ultralytics config (6 classes)
│   ├── manifest.json
│   └── {train,val,test}/{images,labels}/
├── car_parts/
│   ├── data.yaml                 # Ultralytics config (21 classes)
│   ├── manifest.json
│   └── {train,val,test}/{images,labels}/
└── car_damages_extra/
    ├── data.yaml                 # Ultralytics config (8 classes)
    ├── manifest.json
    └── {train,val,test}/{images,labels}/
```

YOLO label line format: `class_id cx cy w h`, all coordinates normalised to `[0, 1]`.

| Dataset | Role | Images | Boxes | Train / Val / Test |
|---|---|---:|---:|---|
| `cardd` | damage (primary) | 4000 | 8740 | 2816 / 810 / 374 (official) |
| `car_parts` | part (optional) | 998 | 15767 | 704 / 145 / 149 |
| `car_damages_extra` | damage (extra) | 814 | 9082 | 569 / 123 / 122 |

Split policy (`src/data/dataset_splitter.py`):

* global seed `42`, ratios 70 / 15 / 15;
* CarDD keeps its official split;
* the part and damage packages share one split assignment keyed on the canonical
  file name, so the 441 paired images never leak across splits;
* `assert_disjoint()` checks for leakage, and the build validates every label line.

### Regenerate

```bash
source .venv/bin/activate
python scripts/inspect_dataset.py cardd --samples 6
python scripts/inspect_dataset.py car_parts_and_damages --samples 6
python scripts/prepare_image_data.py            # symlinks (recommended)
python scripts/prepare_image_data.py --copy     # real copies
```

Expected console summary:

```text
[cardd]             role=damage images=4000 boxes=8740  splits {'train': 2816, 'val': 810,  'test': 374}
[car_parts]         role=part   images=998  boxes=15767 splits {'train': 704,  'val': 145,  'test': 149}
[car_damages_extra] role=damage images=814  boxes=9082  splits {'train': 569,  'val': 123,  'test': 122}
Paired part+damage images kept in the same split: 441
```

---

## 4. What is **not** available

* **No severity labels.** Do not report severity accuracy. The output field is always
  `"unknown"`. See `src/severity/severity_labels.py` for a proposed human-labelling
  protocol if the team decides to create a reviewed subset.
* **No vehicle identity / claim id** in either dataset, so the split cannot be grouped
  by vehicle beyond the exact-duplicate pairing described above.
* **No trained model weights** in the repository. Training runs on Google Colab or
  Kaggle (see `notebooks/04_image_training_colab.ipynb`).

---

## 5. Quick sanity check

```bash
source .venv/bin/activate
python - <<'PY'
from src.data.load_data import describe_datasets
import json
print(json.dumps(describe_datasets(), indent=2)[:2000])
PY
```

---

## 6. Moving the data to Google Colab (ZIP)

The raw data is ~9 GB, but the pipeline only needs the annotated images. Package a
compact archive with:

```bash
source .venv/bin/activate
python scripts/package_datasets.py
```

This creates two files in the repository root (both Git-ignored):

| File | Size (approx.) | Contents |
|---|---|---|
| `image_datasets.zip` | 4.1 GB | `CarDD_release/CarDD_COCO` + both part/damage `File1` packages |
| `insurance-fraud-detection-code.zip` | 0.2 MB | code, notebooks, docs and small reports (no data, no `.venv`, no `.git`) |

Excluded on purpose: `CarDD_SOD` (not used), `masks_human/`, `masks_machine/`
(auxiliary masks, not photographs) and macOS junk. All annotations and images used by
the pipeline are included.

Upload **both** ZIPs to:

```text
My Drive/insurance-fraud-detection/
```

Then in Colab, replace the symlink part of notebook cell 2 with:

```python
from google.colab import drive
drive.mount('/content/drive')

!unzip -q "/content/drive/MyDrive/insurance-fraud-detection/insurance-fraud-detection-code.zip" -d /content
%cd /content/insurance-fraud-detection
!unzip -q "/content/drive/MyDrive/insurance-fraud-detection/image_datasets.zip" -d data/raw/vehicle_images
!pip -q install -r requirements.txt
!python scripts/check_environment.py
```

After unzipping, `data/raw/vehicle_images/` already has the layout this project
expects, so no Drive symlinks are needed. Continue with
`python scripts/prepare_image_data.py --copy`.
