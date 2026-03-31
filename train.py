"""OCD Classification Experiment — agent modifies this file."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from prepare import get_selection_data, cross_validate_model

X, y, feature_names = get_selection_data()

model = RandomForestClassifier(
    n_estimators=100, class_weight='balanced', random_state=42
)

results = cross_validate_model(model, X, y)
print(f"val_auc={results['val_auc']:.6f}")
print(f"val_auc_std={results['val_auc_std']:.6f}")
