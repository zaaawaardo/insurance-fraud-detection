# Integration dashboard — existing results only

This is an **additive** integration layer for the existing project. It does not
restart the project, retrain models, rebuild NLP/CNN, or modify any existing
dataset, notebook, model, or prediction CSV.

## Run

From the project root (`insurance-fraud-detection`):

```bash
python run_app.py
# then open http://127.0.0.1:8000/
```

Optional: `python run_app.py --port 8001 --host 127.0.0.1`.

Dependencies: Python standard library plus `pandas`, `numpy`, `scikit-learn`,
and `joblib`, declared in `requirements.txt`. No web framework is required.

## Local data required

Three source files are intentionally excluded from Git and must be provisioned
locally. This repository does not specify an owner or a download link; obtain
them through the project's normal data distribution process and place them at
the exact paths below. Do not commit them until their owners approve.

| Path | Purpose | Expected SHA-256 |
|---|---|---|
| `DATA/predictions/nlp/text_oof_scores.csv` | Original NLP OOF scores shown in the NLP panel | `41846d1480af62fa18c2d2c412e3cbdf61b951f062dbb819021aedef489495b3` |
| `DATA/predictions/cnn/cnn_test_predictions.csv` | Original CNN damage predictions shown in the CNN panel | `43ac9e48b4bc2fcb7bb20ee8863a20ece698b3c4edc17e51e872523035d5a00a` |
| `DATA/row/insurance_claims/fraud_oracle.csv` | Distinct values for the Random Forest form selects only | `8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baebb5ccfa9a6` |

These are the same three entries recorded in `config/artifact_hashes.json`.
A local copy can be checked without modifying it, for example:

```bash
python -c "import hashlib; print(hashlib.sha256(open('DATA/predictions/nlp/text_oof_scores.csv','rb').read()).hexdigest())"
```

If a prediction CSV is absent, its panel shows `DATA NOT AVAILABLE` and no
replacement rows or metrics are generated. If `fraud_oracle.csv` is absent,
the RF form shows `LOCAL OPTIONS NOT AVAILABLE`; RF metadata and RF prediction
remain available because they use only `predict.py` and the frozen RF v2 artifacts.
Other modules are not blocked.

## What is displayed

| Panel | Source | Behaviour |
|---|---|---|
| **Random Forest** | `predict.py` + frozen `models/candidates/random_forest_v2/pipeline.pkl` and `threshold.pkl` | Live fraud prediction from the 23-feature `contract_23`; probability and fixed 0.50 threshold shown. Winner: `rf_tuned_contract_23`. No retraining. Form options require the local `fraud_oracle.csv`; prediction does not. |
| **NLP results** | `DATA/predictions/nlp/text_oof_scores.csv` | Original rows/scores are validated, then displayed with filters and a derived summary. No live NLP model is run. If the CSV is absent: `DATA NOT AVAILABLE`. |
| **CNN results** | `DATA/predictions/cnn/cnn_test_predictions.csv` | Original damage-type predictions/scores are validated and displayed. Not a fraud verdict. If the CSV is absent: `DATA NOT AVAILABLE`. |
| **Overview / About** | All of the above + `config/artifact_hashes.json` | Separate module cards, independence notice, and preservation check with three statuses. |

There is **no combined score, average, join, or crosswalk**. The application
never attempts to relate `PolicyNumber`, `ClaimID`, and `image_id`.

## CSV columns identified

### `text_oof_scores.csv` (652 rows, 6 columns)

| Column | Information |
|---|---|
| `row_id` | 0–651, unique; source-row index within the NLP file only |
| `ClaimID` | `CLM-000002` … `CLM-001315`, unique; identifier inside the NLP file only |
| `Description` | Original claim text (unique for all 652 rows) |
| `FraudLabel` | Original NLP label: 0 (non-fraud, 582) / 1 (fraud, 70) |
| `split` | Original NLP split: `train` (521) / `test` (131) |
| `p_text_fraud` | Original text fraud score, 0.0062–0.5259 |

No nulls. No `PolicyNumber` or `image_id`.

### `cnn_test_predictions.csv` (374 rows, 16 columns)

| Column group | Information |
|---|---|
| `image_id` | `000012.jpg` … `003994.jpg`, unique; identifier inside the CNN file only |
| `true_damage_types`, `predicted_damage_types` | Semicolon-separated damage labels (6 possible types) |
| `exact_match` | 1 for 237/374 rows, 0 otherwise |
| `dent_true` / `dent_score`, `scratch_true` / `scratch_score`, `crack_true` / `crack_score`, `glass_shatter_true` / `glass_shatter_score`, `lamp_broken_true` / `lamp_broken_score`, `tire_flat_true` / `tire_flat_score` | Ground-truth flags and predicted scores, all in [0, 1] |

No nulls. No `ClaimID`, `PolicyNumber`, fraud label, or fraud probability.
Damage labels are **not** fraud labels.

## Validation

`integration/validation.py` checks exact column sets, nulls, duplicate IDs,
identifier formats, binary labels, score ranges, and non-empty text. Problems
are shown in the dashboard as `VALIDATION ERROR`; no value is guessed or
repaired. Rows are read with pandas and copied verbatim into JSON responses.

Derived metrics (confusion at 0.5 for NLP; per-damage agreement at 0.5 for CNN)
are clearly labelled `derived_from_csv` and never written to the source files.
The original `p_text_fraud` and `*_score` values remain untouched.

## Preservation

`config/artifact_hashes.json` records SHA-256 hashes of the 21 files that
existed before integration work began. `integration/preservation.py` re-checks
them on every summary request. The **About** panel uses three statuses:
`UNCHANGED` when all 21 files are present and every hash matches,
`LOCAL DATA MISSING` when one of the three local files listed above is absent
but every present file still matches, and `CHANGED` when any SHA-256 mismatch
or manifest problem occurs. A real mismatch is always reported; missing local
data is never presented as a successful full verification. During integration,
the hashes of `.gitignore`, `requirements.txt` and `predict.py` were refreshed
because those files were intentionally updated; the other 18 entries remain
exactly as recorded before integration.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/summary` | Three separated module sections, notice, validation and preservation status |
| GET | `/api/rf/fields` | 23 `contract_23` field definitions from the frozen pipeline preprocessor and local tabular CSV; `LOCAL OPTIONS NOT AVAILABLE` if that CSV is absent |
| POST | `/api/rf/predict` | Calls `predict_fraud()` with submitted features; uses the frozen winner pipeline and threshold 0.50 |
| GET | `/api/nlp/rows?search=&split=&label=&limit=&offset=` | Filtered original NLP rows; `DATA NOT AVAILABLE` if the CSV is absent |
| GET | `/api/cnn/rows?search=&damage=&exact=&limit=&offset=` | Filtered original CNN rows; `DATA NOT AVAILABLE` if the CSV is absent |
| GET | `/api/preservation` | Hash verification result with `UNCHANGED`, `LOCAL DATA MISSING` or `CHANGED` status |

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests are read-only: they validate the real CSVs in memory, verify original
row values, reject deliberately corrupted in-memory frames, confirm module
separation, and smoke-test the frozen RF v2 prediction path and contract. Tests that need
the three local files are skipped when those files are absent; the preservation
test still fails on any SHA-256 mismatch, unexpected missing file or manifest
error.

## Files added for the dashboard

```
run_app.py
INTEGRATION_README.md
config/artifact_hashes.json
integration/__init__.py
integration/config.py
integration/validation.py
integration/datasets.py
integration/rf_adapter.py
integration/service.py
integration/preservation.py
integration/server.py
integration/static/index.html
integration/static/styles.css
integration/static/app.js
tests/__init__.py
tests/test_integration.py
```

`predict.py` is an existing file updated to load the frozen RF v2 pipeline and
threshold. The artifacts under `models/candidates/random_forest_v2/` are
read-only and are not regenerated by the dashboard.

## Enabling genuine fusion later (not implemented)

Fusion would require an authoritative shared manifest with one claim key per
record for all three modules, aligned splits, leak-free tabular OOF scores,
real NLP/CNN artifacts, and a common fraud label. Until that exists, this
application intentionally keeps the three result streams separate.
