"""OCD Classification Experiment — agent modifies this file."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from prepare import get_selection_data, cross_validate_model

X, y, feature_names = get_selection_data()

model = LogisticRegression(
    C=1.0, l1_ratio=0.8, solver='saga',
    class_weight='balanced',
    max_iter=2000, random_state=42
)

results = cross_validate_model(model, X, y)
print(f"val_auc={results['val_auc']:.6f}")
print(f"val_auc_std={results['val_auc_std']:.6f}")
