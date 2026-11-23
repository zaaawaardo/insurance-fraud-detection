# Inspection report: car_parts_and_damages
Root: `/home/moh/Projects/insurance-fraud-detection/data/raw/vehicle_images/Car parts and car damages dataset`

## Folder tree
```
Car parts and car damages dataset/
    Car damages dataset/  (3994 files inside)
        File1/  (3992 files inside)
            ann/  (998 files inside)
            img/  (998 files inside)
            masks_human/  (998 files inside)
            masks_machine/  (998 files inside)
        @PaxHeader
        meta.json
    Car parts dataset/  (3258 files inside)
        File1/  (3256 files inside)
            ann/  (814 files inside)
            img/  (814 files inside)
            masks_human/  (814 files inside)
            masks_machine/  (814 files inside)
        @PaxHeader
        meta.json
```

## Files
- Image files on disk: **1812**
- Extensions: {'.png': 5254, '.json': 1814, '.jpg': 181, '(none)': 2, '.jpeg': 1}
- File names that repeat in different folders: 441

## Image quality
- Corrupted: **0**
- Exact duplicate groups (same bytes): **441**
- Near-duplicate groups (same visual hash, different bytes): **0**
- Size stats: {'width_min': 487, 'width_median': 714.5, 'width_max': 1122, 'height_min': 280, 'height_median': 479.0, 'height_max': 690}

## Annotation sets found: 2

### `Car damages dataset/File1` (supervisely, role: **part**)
- Images listed: 998 (with annotations: 998, without: 0)
- Annotations: **15767**; geometry: {'polygon': 15767}
- Annotations per image: {'min': 2, 'median': 17.0, 'max': 24}
- BBox area / image area: {'min': 8.878136479153025e-05, 'median': 0.031407191482554525, 'max': 0.9526756247053276}
- Imbalance (largest class / smallest class): 4.6
- Declared classes unused: []
- Extra annotation fields: []
- Notes: ["Folder name suggests 'damages' but the class names are part classes. Roles are decided from class names, not folder names - verify in the report."]

| Class | Annotations | Images | Name-hint kind (verify!) |
|---|---:|---:|---|
| Back-window | 1237 | 812 | part |
| Mirror | 987 | 839 | part |
| Front-window | 951 | 826 | part |
| Fender | 935 | 895 | part |
| Front-door | 917 | 905 | part |
| Headlight | 914 | 658 | part |
| Front-wheel | 885 | 879 | part |
| Back-wheel | 865 | 856 | part |
| Rocker-panel | 860 | 858 | part |
| Quarter-panel | 855 | 838 | part |
| Roof | 793 | 790 | part |
| Back-door | 721 | 714 | part |
| Tail-light | 721 | 470 | part |
| Hood | 712 | 712 | part |
| Front-bumper | 705 | 693 | part |
| Windshield | 632 | 631 | part |
| Grille | 577 | 531 | part |
| Back-bumper | 443 | 441 | part |
| Trunk | 416 | 351 | part |
| License-plate | 370 | 368 | part |
| Back-windshield | 271 | 270 | part |

### `Car parts dataset/File1` (supervisely, role: **damage**)
- Images listed: 814 (with annotations: 814, without: 0)
- Annotations: **9084**; geometry: {'polygon': 9084}
- Annotations per image: {'min': 1, 'median': 9.0, 'max': 136}
- BBox area / image area: {'min': 0.0, 'median': 0.0024326043406391216, 'max': 0.6594951485558638}
- Imbalance (largest class / smallest class): 42.7
- Declared classes unused: []
- Extra annotation fields: []
- Notes: ["Folder name suggests 'parts' but the class names are damage classes. Roles are decided from class names, not folder names - verify in the report."]

| Class | Annotations | Images | Name-hint kind (verify!) |
|---|---:|---:|---|
| Scratch | 3242 | 517 | damage |
| Dent | 1664 | 629 | damage |
| Broken part | 1500 | 664 | damage |
| Paint chip | 1356 | 279 | damage |
| Missing part | 632 | 434 | damage |
| Flaking | 337 | 108 | damage |
| Corrosion | 277 | 109 | damage |
| Cracked | 76 | 67 | damage |

## Problems
- Listed in annotations but missing on disk: 0
- On disk but in no annotation set: 0
- Unrecognised files: []

## Severity labels
NO severity labels found in class names or annotation field names. This does not prove none exist elsewhere (e.g. a separate file) - treat severity as NOT available until verified.
[]

### Verification audit (2026-11-23)

Re-checked the raw files directly:

* Both `meta.json` files declare only part classes (21) and damage classes (8);
  `tags` is empty in both.
* All 1812 Supervisely annotation JSON files were parsed. Keys are only
  `description, objects, size, tags`; object keys are `classTitle, geometryType,
  points, tags, ...`. No tags exist anywhere and no annotation text contains
  severity words (`sever`, `severe`, `moderate`, `minor`, `mild`, `slight`, `major`,
  `grade`, `level`, `serious`, `intensity`, `degree`).
* No filename in the dataset contains a severity word.

Conclusion: severity is genuinely unlabelled. Severity output stays `"unknown"`.

## Part/damage pairing
{
  "images_with_part_class": 998,
  "images_with_damage_class": 814,
  "images_with_both_part_and_damage": 441,
  "example_paired_images": [
    "Car damages 101.png",
    "Car damages 102.jpg",
    "Car damages 103.png",
    "Car damages 104.png",
    "Car damages 105.png",
    "Car damages 106.png",
    "Car damages 1061.png",
    "Car damages 1062.png",
    "Car damages 1063.png",
    "Car damages 1064.png"
  ],
  "caveat": "Based on class-name hints (src/config.py) and on file NAMES being identical across annotation sets. Identical names could still be different pictures. Confirm by viewing images before relying on this."
}

## Documented vs measured
- Measured: 1812 image files, 24851 annotations, 29 classes in use.
- Documented part_images = 998
- Documented damage_images = 814
- Documented polygons_total = 24851
- Documented n_part_classes = 21
- Documented n_damage_classes = 8
