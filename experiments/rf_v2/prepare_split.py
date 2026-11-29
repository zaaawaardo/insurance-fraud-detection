"""Reserve the new untouched stratified holdout before any tuning."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from common import (
    BASELINE_RF_PARAMS,
    DATA_PATH,
    HOLDOUT_RANDOM_STATE,
    HOLDOUT_SIZE,
    SPLIT_MANIFEST_PATH,
    environment_info,
    feature_variant,
    load_raw,
    make_preprocessor,
    sha256,
    write_json,
)


def main() -> None:
    _, X_full, y = load_raw()
    baseline_features = feature_variant("contract_23")[0]

    X_contract = X_full[baseline_features].reset_index(drop=True)
    X_age = X_full[baseline_features + ["Age"]].reset_index(drop=True)

    indices = np.arange(len(y))
    development_index, holdout_index = train_test_split(
        indices,
        test_size=HOLDOUT_SIZE,
        random_state=HOLDOUT_RANDOM_STATE,
        stratify=y,
    )
    development_index = np.sort(development_index)
    holdout_index = np.sort(holdout_index)

    # Old inspected test set (seed 42) is computed only to quantify overlap.
    _, old_test_index = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    overlap_count = len(set(holdout_index.tolist()) & set(old_test_index.tolist()))

    # Verify the input contract and the internal redundant-feature drop on
    # development rows only.
    verification_rows = development_index[:20]
    contract_preprocessor = make_preprocessor(
        *feature_variant("contract_23"), scale_numeric=True
    )
    contract_preprocessor.fit(X_contract.iloc[verification_rows])
    contract_output_features = contract_preprocessor.transform(
        X_contract.iloc[verification_rows]
    ).shape[1]

    no_vehicle_preprocessor = make_preprocessor(
        *feature_variant("no_vehicle_category"), scale_numeric=True
    )
    no_vehicle_preprocessor.fit(X_contract.iloc[verification_rows])
    no_vehicle_output_features = no_vehicle_preprocessor.transform(
        X_contract.iloc[verification_rows]
    ).shape[1]

    manifest = {
        "purpose": "New untouched holdout reserved before RF v2 tuning",
        "created_with": "experiments/rf_v2/prepare_split.py",
        "data_path": str(DATA_PATH.relative_to(DATA_PATH.parents[3])),
        "data_sha256": sha256(DATA_PATH),
        "random_state": HOLDOUT_RANDOM_STATE,
        "holdout_size": HOLDOUT_SIZE,
        "stratified_on": "FraudFound_P",
        "row_counts": {
            "total": int(len(y)),
            "development": int(len(development_index)),
            "holdout": int(len(holdout_index)),
        },
        "class_distribution": {
            "development": {
                "non_fraud": int((y.iloc[development_index] == 0).sum()),
                "fraud": int((y.iloc[development_index] == 1).sum()),
                "fraud_rate": float(y.iloc[development_index].mean()),
            },
            "holdout": {
                "non_fraud": int((y.iloc[holdout_index] == 0).sum()),
                "fraud": int((y.iloc[holdout_index] == 1).sum()),
                "fraud_rate": float(y.iloc[holdout_index].mean()),
            },
        },
        "old_inspected_test_overlap": {
            "old_test_random_state": 42,
            "overlapping_rows": overlap_count,
            "note": (
                "A different random split from the same finite dataset necessarily "
                "reuses some rows inspected in the previous audit. This holdout is "
                "untouched by the new tuning workflow, but it is not an independent "
                "future dataset."
            ),
        },
        "development_indices": development_index.tolist(),
        "holdout_indices": holdout_index.tolist(),
        "input_contract": {
            "baseline_feature_names": baseline_features,
            "count": len(baseline_features),
            "contract_pipeline_feature_names_after_fit_check": list(
                contract_preprocessor.feature_names_in_
            ),
            "contract_transformed_feature_count": int(contract_output_features),
            "no_vehicle_category_input_feature_names_after_fit_check": list(
                no_vehicle_preprocessor.feature_names_in_
            ),
            "no_vehicle_category_transformed_feature_count": int(no_vehicle_output_features),
        },
        "age_experimental_input_features": list(X_age.columns),
        "baseline_rf_configuration": BASELINE_RF_PARAMS,
        "environment": environment_info(),
    }
    write_json(SPLIT_MANIFEST_PATH, manifest)

    print(f"Wrote: {SPLIT_MANIFEST_PATH.relative_to(DATA_PATH.parents[3])}")
    print(f"Total rows: {len(y)}")
    print(f"Development rows: {len(development_index)}")
    print(f"Holdout rows: {len(holdout_index)}")
    print(
        "Development fraud:",
        int((y.iloc[development_index] == 1).sum()),
        f"({y.iloc[development_index].mean():.4%})",
    )
    print(
        "Holdout fraud:",
        int((y.iloc[holdout_index] == 1).sum()),
        f"({y.iloc[holdout_index].mean():.4%})",
    )
    print(f"Overlap with previously inspected seed-42 test set: {overlap_count} rows")
    print(f"Contract input feature count: {len(baseline_features)}")
    print(
        "Contract preprocessor records all 23 inputs:",
        list(contract_preprocessor.feature_names_in_) == baseline_features,
    )
    print(
        "No-VehicleCategory preprocessor still records all 23 inputs:",
        list(no_vehicle_preprocessor.feature_names_in_) == baseline_features,
    )
    print(
        "Transformed feature counts:",
        {
            "contract_23": int(contract_output_features),
            "no_vehicle_category": int(no_vehicle_output_features),
        },
    )


if __name__ == "__main__":
    main()
