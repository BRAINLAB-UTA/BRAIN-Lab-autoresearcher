"""Frozen infrastructure for autoresearch-ocd. Agent NEVER edits this file.

Provides data loading, subject matching, site-stratified OCD splitting,
repeated k-fold cross-validation, and HC_train exclusion guard.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_score,
)
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SUBJECT_LISTS_DIR = os.path.join(DATA_DIR, "subject_lists")
SEED = 42

# Cache to avoid recomputing on every import
_cache = {}


def _load_subject_ids(filename):
    """Load SubjectIDs from a processed CSV file."""
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path, usecols=["SubjectID"])
    return set(df["SubjectID"].astype(str))


def _load_deviation_data():
    """Load the full deviation scores dataset."""
    path = os.path.join(DATA_DIR, "deviation_scores.csv")
    df = pd.read_csv(path)
    df["SubjectID"] = df["SubjectID"].astype(str)
    return df


def _get_ocd_split():
    """Site-stratified 80/20 split of OCD subjects. Cached after first call.

    Returns (ocd_train_ids, ocd_test_ids) as sets of SubjectID strings.
    """
    if "ocd_split" in _cache:
        return _cache["ocd_split"]

    # Check if pre-computed split exists
    train_path = os.path.join(SUBJECT_LISTS_DIR, "ocd_train_ids.csv")
    test_path = os.path.join(SUBJECT_LISTS_DIR, "ocd_test_ids.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        ocd_train_ids = set(pd.read_csv(train_path)["SubjectID"].astype(str))
        ocd_test_ids = set(pd.read_csv(test_path)["SubjectID"].astype(str))
        _cache["ocd_split"] = (ocd_train_ids, ocd_test_ids)
        return _cache["ocd_split"]

    # Compute site-stratified split
    ocd_df = pd.read_csv(os.path.join(DATA_DIR, "processed_ocd_all.csv"),
                         usecols=["SubjectID", "Site"])
    ocd_df["SubjectID"] = ocd_df["SubjectID"].astype(str)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEED
    )
    train_idx, test_idx = next(splitter.split(ocd_df, ocd_df["Site"]))

    ocd_train_ids = set(ocd_df.iloc[train_idx]["SubjectID"])
    ocd_test_ids = set(ocd_df.iloc[test_idx]["SubjectID"])

    # Save for reproducibility
    os.makedirs(SUBJECT_LISTS_DIR, exist_ok=True)
    pd.DataFrame({"SubjectID": sorted(ocd_train_ids)}).to_csv(train_path, index=False)
    pd.DataFrame({"SubjectID": sorted(ocd_test_ids)}).to_csv(test_path, index=False)

    _cache["ocd_split"] = (ocd_train_ids, ocd_test_ids)
    return _cache["ocd_split"]


def _get_feature_columns(df):
    """Return deviation feature column names."""
    return [c for c in df.columns if c.startswith("deviation_")]


def get_selection_data():
    """Load deviation scores for the selection set (HC_val + OCD_train).

    - HC_train subjects are EXCLUDED (hard guard with error check)
    - OCD split: site-stratified 80/20, seed=42
    - Returns (X, y, feature_names)
    """
    if "selection" in _cache:
        return _cache["selection"]

    dev_df = _load_deviation_data()
    hc_train_ids = _load_subject_ids("processed_control_train.csv")
    hc_val_ids = _load_subject_ids("processed_control_val.csv")
    ocd_train_ids, _ = _get_ocd_split()

    # Hard guard: ensure no HC_train subjects leak into selection set
    selection_ids = hc_val_ids | ocd_train_ids
    leaked = selection_ids & hc_train_ids
    if leaked:
        raise ValueError(
            f"HC_train subjects found in selection set! Leaked IDs: {leaked}. "
            "This would cause circular z-score contamination."
        )

    # Filter deviation data to selection set
    selection_df = dev_df[dev_df["SubjectID"].isin(selection_ids)].copy()

    feature_cols = _get_feature_columns(selection_df)
    X = selection_df[feature_cols].values.astype(np.float32)
    y = selection_df["Diagnosis"].values.astype(int)
    feature_names = feature_cols

    _cache["selection"] = (X, y, feature_names)
    return X, y, feature_names


def cross_validate_model(estimator, X, y):
    """Run RepeatedStratifiedKFold(5-fold x 3 repeats) with ROC-AUC scoring.

    Handles Pipeline objects correctly (fit on train folds only).
    Accepts sklearn estimators, Pipelines, or sklearn-compatible wrappers.

    Returns:
        dict with keys: val_auc, val_auc_std, val_balanced_accuracy, fold_aucs
    """
    cv = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=3, random_state=SEED
    )

    # ROC-AUC scoring
    auc_scores = cross_val_score(
        estimator, X, y, cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise"
    )

    # Balanced accuracy scoring
    bal_acc_scores = cross_val_score(
        estimator, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1, error_score="raise"
    )

    return {
        "val_auc": float(np.mean(auc_scores)),
        "val_auc_std": float(np.std(auc_scores)),
        "val_balanced_accuracy": float(np.mean(bal_acc_scores)),
        "fold_aucs": auc_scores.tolist(),
    }


def get_holdout_data():
    """FOR eval_test.py ONLY. Returns HC_test + OCD_test deviation scores.

    This function must NOT be imported by train.py.
    Returns (X_holdout, y_holdout)
    """
    dev_df = _load_deviation_data()
    hc_test_ids = _load_subject_ids("processed_control_test.csv")
    _, ocd_test_ids = _get_ocd_split()

    holdout_ids = hc_test_ids | ocd_test_ids
    holdout_df = dev_df[dev_df["SubjectID"].isin(holdout_ids)].copy()

    feature_cols = _get_feature_columns(holdout_df)
    X = holdout_df[feature_cols].values.astype(np.float32)
    y = holdout_df["Diagnosis"].values.astype(int)

    return X, y


def get_selection_data_no_hc_val():
    """FOR eval_test.py sensitivity analysis ONLY.

    Returns OCD_train only (no HC_val), for testing whether HC_val
    early stopping contamination affects results.
    Returns (X, y, feature_names)
    """
    dev_df = _load_deviation_data()
    ocd_train_ids, _ = _get_ocd_split()

    ocd_df = dev_df[dev_df["SubjectID"].isin(ocd_train_ids)].copy()

    feature_cols = _get_feature_columns(ocd_df)
    X = ocd_df[feature_cols].values.astype(np.float32)
    y = ocd_df["Diagnosis"].values.astype(int)

    return X, y, feature_cols


if __name__ == "__main__":
    # Run once to generate OCD split and verify data integrity
    print("=== Autoresearch-OCD Data Verification ===\n")

    X_sel, y_sel, feat_names = get_selection_data()
    print(f"Selection set: {X_sel.shape[0]} subjects, {X_sel.shape[1]} features")
    print(f"  HC (Diagnosis=0): {(y_sel == 0).sum()}")
    print(f"  OCD (Diagnosis=1): {(y_sel == 1).sum()}")
    print(f"  Class ratio: {(y_sel == 0).sum() / len(y_sel):.1%} HC / {(y_sel == 1).sum() / len(y_sel):.1%} OCD")
    print(f"  Features: {feat_names[:3]}...{feat_names[-3:]}")

    X_hold, y_hold = get_holdout_data()
    print(f"\nHoldout set: {X_hold.shape[0]} subjects, {X_hold.shape[1]} features")
    print(f"  HC (Diagnosis=0): {(y_hold == 0).sum()}")
    print(f"  OCD (Diagnosis=1): {(y_hold == 1).sum()}")

    X_no_hc, y_no_hc, _ = get_selection_data_no_hc_val()
    print(f"\nSelection (no HC_val): {X_no_hc.shape[0]} subjects")
    print(f"  All OCD: {(y_no_hc == 1).sum()}")

    ocd_train, ocd_test = _get_ocd_split()
    print(f"\nOCD split: {len(ocd_train)} train / {len(ocd_test)} test")
    print(f"Subject lists saved to: {SUBJECT_LISTS_DIR}")

    # Verify no overlap between selection and holdout
    hc_val_ids = _load_subject_ids("processed_control_val.csv")
    hc_test_ids = _load_subject_ids("processed_control_test.csv")
    sel_ids = hc_val_ids | ocd_train
    hold_ids = hc_test_ids | ocd_test
    overlap = sel_ids & hold_ids
    print(f"\nSelection/holdout overlap: {len(overlap)} subjects (should be 0)")

    print("\n=== Verification complete ===")
