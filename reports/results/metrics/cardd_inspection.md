# Inspection report: cardd
Root: `/home/moh/Projects/insurance-fraud-detection/data/raw/vehicle_images/CarDD_release/CarDD_COCO`

## Folder tree
```
CarDD_COCO/
    annotations/  (4 files inside)
        image_info.xlsx
        instances_test2017.json
        instances_train2017.json
        instances_val2017.json
    test2017/  (374 files inside)
        000012.jpg
        000015.jpg
        000023.jpg
        000033.jpg
        000040.jpg
        000042.jpg
        000044.jpg
        000057.jpg
        000082.jpg
        000088.jpg
        000090.jpg
        000106.jpg
        ... 362 more files
    train2017/  (2816 files inside)
        000001.jpg
        000002.jpg
        000003.jpg
        000004.jpg
        000005.jpg
        000006.jpg
        000007.jpg
        000008.jpg
        000009.jpg
        000010.jpg
        000011.jpg
        000014.jpg
        ... 2804 more files
    val2017/  (810 files inside)
        000013.jpg
        000016.jpg
        000017.jpg
        000024.jpg
        000025.jpg
        000034.jpg
        000035.jpg
        000038.jpg
        000047.jpg
        000054.jpg
        000058.jpg
        000059.jpg
        ... 798 more files
```

## Files
- Image files on disk: **4000**
- Extensions: {'.jpg': 4000, '.json': 3, '.xlsx': 1}
- File names that repeat in different folders: 0

## Image quality
- Corrupted: **0**
- Exact duplicate groups (same bytes): **0**
- Near-duplicate groups (same visual hash, different bytes): **0**
- Size stats: {'width_min': 562, 'width_median': 1000.0, 'width_max': 1000, 'height_min': 333, 'height_median': 667.0, 'height_max': 1000}

## Annotation sets found: 3

### `annotations/instances_test2017.json` (coco, role: **damage**)
- Images listed: 374 (with annotations: 374, without: 0)
- Annotations: **785**; geometry: {'polygon': 785}
- Annotations per image: {'min': 1, 'median': 2.0, 'max': 12}
- BBox area / image area: {'min': 0.0006142678899082567, 'median': 0.0847949618666667, 'max': 1.0}
- Imbalance (largest class / smallest class): 9.6
- Declared classes unused: []
- Extra annotation fields: ['attributes']

| Class | Annotations | Images | Name-hint kind (verify!) |
|---|---:|---:|---|
| scratch | 307 | 183 | damage |
| dent | 236 | 157 | damage |
| glass shatter | 71 | 71 | ambiguous |
| crack | 70 | 48 | damage |
| lamp broken | 69 | 65 | ambiguous |
| tire flat | 32 | 31 | ambiguous |

### `annotations/instances_train2017.json` (coco, role: **damage**)
- Images listed: 2816 (with annotations: 2816, without: 0)
- Annotations: **6211**; geometry: {'polygon': 6211}
- Annotations per image: {'min': 1, 'median': 2.0, 'max': 13}
- BBox area / image area: {'min': 0.00017483748125936974, 'median': 0.0785962495468278, 'max': 1.0}
- Imbalance (largest class / smallest class): 11.4
- Declared classes unused: []
- Extra annotation fields: ['attributes']

| Class | Annotations | Images | Name-hint kind (verify!) |
|---|---:|---:|---|
| scratch | 2560 | 1507 | damage |
| dent | 1806 | 1242 | damage |
| crack | 651 | 434 | damage |
| lamp broken | 494 | 489 | ambiguous |
| glass shatter | 475 | 469 | ambiguous |
| tire flat | 225 | 219 | ambiguous |

### `annotations/instances_val2017.json` (coco, role: **damage**)
- Images listed: 810 (with annotations: 810, without: 0)
- Annotations: **1744**; geometry: {'polygon': 1744}
- Annotations per image: {'min': 1, 'median': 2.0, 'max': 12}
- BBox area / image area: {'min': 0.00018168277945619315, 'median': 0.0832765543415418, 'max': 1.0}
- Imbalance (largest class / smallest class): 11.7
- Declared classes unused: []
- Extra annotation fields: ['attributes']

| Class | Annotations | Images | Name-hint kind (verify!) |
|---|---:|---:|---|
| scratch | 728 | 431 | damage |
| dent | 501 | 352 | damage |
| crack | 177 | 122 | damage |
| lamp broken | 141 | 139 | ambiguous |
| glass shatter | 135 | 134 | ambiguous |
| tire flat | 62 | 59 | ambiguous |

## Problems
- Listed in annotations but missing on disk: 0
- On disk but in no annotation set: 0
- Unrecognised files: []

## Severity labels
NO severity labels found in class names or annotation field names. This does not prove none exist elsewhere (e.g. a separate file) - treat severity as NOT available until verified.
[]

### Verification audit (2026-11-23)

Re-checked the raw files directly:

* `instances_{train,val,test}2017.json`: categories are only `dent, scratch, crack,
  glass shatter, lamp broken, tire flat`. Annotation keys are
  `area, attributes, bbox, category_id, id, image_id, iscrowd, segmentation`; the only
  `attributes` value across all 8740 annotations is `{"occluded": false}`.
* `image_info.xlsx`: columns are `id, file_name, width, height, file_size (KB),
  #instances, #categories, shooting angle, complete or partial, color`. All 4031
  cell strings were scanned for severity words — zero matches. (`minor`/`major`
  appear only in Excel font-scheme metadata, not in cell data.)
* No filename in the dataset contains a severity word.

Conclusion: severity is genuinely unlabelled. Severity output stays `"unknown"`.

## Part/damage pairing
{
  "images_with_part_class": 0,
  "images_with_damage_class": 3099,
  "images_with_both_part_and_damage": 0,
  "example_paired_images": [],
  "caveat": "Based on class-name hints (src/config.py) and on file NAMES being identical across annotation sets. Identical names could still be different pictures. Confirm by viewing images before relying on this."
}

## Documented vs measured
- Measured: 4000 image files, 8740 annotations, 6 classes in use.
- Documented images_approx = 4000
- Documented instances_min = 9000
- Documented n_damage_classes = 6
