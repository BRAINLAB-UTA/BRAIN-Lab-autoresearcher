"""Post-loop holdout evaluation for autoresearch-ocd.

Run manually AFTER the autoresearch loop finishes:
    uv run eval_test.py

This script evaluates the best model (current train.py) on the held-out
test set that was never seen during the autoresearch loop.
"""
import os
import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from prepare import (
    get_selection_data,
    get_holdout_data,
    get_sensitivity_data,
)


def bootstrap_auc(y_true, y_prob, n_bootstraps=1000, seed=42):
    """Compute bootstrap 95% CI for AUC."""
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    aucs = np.array(aucs)
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def count_experiments():
    """Count total experiments from results.tsv."""
    results_path = os.path.join(os.path.dirname(__file__), "results.tsv")
    if not os.path.exists(results_path):
        return 0
    df = pd.read_csv(results_path, sep="\t")
    return len(df)


def load_best_model():
    """Dynamically import the model from the current train.py.

    Executes train.py in an isolated namespace and extracts the model
    (or pipeline) that was passed to cross_validate_model().
    """
    import prepare as _prepare

    # Intercept cross_validate_model to capture the estimator
    captured = {}
    _original_cv = _prepare.cross_validate_model

    def _capture_cv(estimator, X, y):
        captured["model"] = estimator
        # Return dummy results so train.py can print val_auc
        return {"val_auc": 0.0, "val_auc_std": 0.0,
                "val_balanced_accuracy": 0.0, "fold_aucs": []}

    _prepare.cross_validate_model = _capture_cv
    try:
        # Execute train.py in isolated namespace
        train_path = os.path.join(os.path.dirname(__file__), "train.py")
        with open(train_path) as f:
            code = f.read()
        exec(compile(code, train_path, "exec"), {"__name__": "__train__"})
    finally:
        _prepare.cross_validate_model = _original_cv

    if "model" not in captured:
        raise RuntimeError("Could not capture model from train.py. "
                           "Ensure train.py calls cross_validate_model().")
    return captured["model"]


def evaluate_model(model, X_train, y_train, X_test, y_test, label=""):
    """Train model and evaluate on test set."""
    fitted = clone(model)
    fitted.fit(X_train, y_train)

    y_prob = fitted.predict_proba(X_test)[:, 1]
    y_pred = fitted.predict(X_test)

    auc = roc_auc_score(y_test, y_prob)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    ci_low, ci_high = bootstrap_auc(y_test, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Test AUC:              {auc:.4f}  (95% CI: [{ci_low:.4f}, {ci_high:.4f}])")
    print(f"  Balanced Accuracy:     {bal_acc:.4f}")
    print(f"  Sensitivity (OCD):     {sensitivity:.4f}")
    print(f"  Specificity (HC):      {specificity:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN={tn}  FP={fp}")
    print(f"    FN={fn}  TP={tp}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["HC", "OCD"]))

    return auc, y_prob, ci_low, ci_high


def main():
    print("=" * 60)
    print("  AUTORESEARCH-OCD: HOLDOUT EVALUATION")
    print("=" * 60)

    n_experiments = count_experiments()
    print(f"\n  Total experiments in loop: {n_experiments}")
    print(f"  Note: Test AUC reflects model selected via {n_experiments} experiments")
    print(f"        on the selection set. True uncertainty is wider than the")
    print(f"        bootstrap CI below.\n")

    # Load data
    X_sel, y_sel, feat_names = get_selection_data()
    X_hold, y_hold = get_holdout_data()

    print(f"  Selection set: {len(y_sel)} subjects ({(y_sel==0).sum()} HC, {(y_sel==1).sum()} OCD)")
    print(f"  Holdout set:   {len(y_hold)} subjects ({(y_hold==0).sum()} HC, {(y_hold==1).sum()} OCD)")

    # Auto-import the best model from train.py
    print(f"\n  Loading best model from train.py...")
    model = load_best_model()
    print(f"  Model: {model}")

    # ---- 1. Primary: Train on selection, evaluate on holdout ----
    auc_primary, y_prob_primary, ci_low, ci_high = evaluate_model(
        model, X_sel, y_sel, X_hold, y_hold,
        label="PRIMARY: Train on selection set, evaluate on holdout"
    )

    # ---- 2. Sensitivity: HC_val contamination check ----
    # Uses HC_test (split 50/50) instead of HC_val to test whether
    # the DVAE early stopping dependency on HC_val inflates results
    X_st, y_st, X_se, y_se = get_sensitivity_data()
    print(f"\n  Sensitivity: {(y_st==0).sum()} HC_test_half + {(y_st==1).sum()} OCD_train → "
          f"eval on {(y_se==0).sum()} HC_test_half + {(y_se==1).sum()} OCD_test")

    auc_sensitivity, _, _, _ = evaluate_model(
        model, X_st, y_st, X_se, y_se,
        label="SENSITIVITY: HC_test instead of HC_val (no DVAE dependency)"
    )
    diff = auc_primary - auc_sensitivity
    print(f"\n  AUC difference (primary - sensitivity): {diff:+.4f}")
    if abs(diff) > 0.05:
        print("  WARNING: >0.05 AUC difference suggests HC_val contamination may matter.")
    else:
        print("  OK: Small difference suggests HC_val early stopping bias is minimal.")

    # ---- 3. Robustness: 10-fold CV on selection set ----
    print(f"\n{'=' * 60}")
    print(f"  ROBUSTNESS: 10-fold CV on selection set")
    print(f"{'=' * 60}")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clone(model), X_sel, y_sel, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  10-fold CV AUC: {cv_scores.mean():.4f} (+-{cv_scores.std():.4f})")
    print(f"  Fold AUCs: {[f'{s:.4f}' for s in cv_scores]}")

    # ---- 4. ROC Curve Plot ----
    fpr, tpr, _ = roc_curve(y_hold, y_prob_primary)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2,
             label=f'Holdout ROC (AUC={auc_primary:.3f}, 95% CI [{ci_low:.3f}, {ci_high:.3f}])')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Chance')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'HC vs OCD Classification — Holdout Evaluation\n'
              f'({n_experiments} experiments in autoresearch loop)')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('holdout_roc_curve.png', dpi=150)
    print(f"\n  ROC curve saved to: holdout_roc_curve.png")

    print(f"\n{'=' * 60}")
    print(f"  EVALUATION COMPLETE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
