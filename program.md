# OCD Classification: Autonomous Experimentation Loop

## Task

Maximize `val_auc` for HC vs OCD classification using deviation scores from a normative DVAE brain imaging pipeline.

## Data Context

- **Features:** 40 z-scored deviation scores (`deviation_mu0`–`deviation_mu19`, `deviation_logvar0`–`deviation_logvar19`) from a VAE trained on healthy controls only
- **Selection set:** ~157 HC + ~970 OCD (**~14% HC / ~86% OCD** — heavily imbalanced)
- **Features are already z-normalized** relative to HC training statistics
- **Signal is expected to be weak** (AUC 0.55–0.65 range). Deviation distributions are nearly identical across HC and OCD. Focus on feature selection and regularization rather than complex architectures. A null result (AUC ~0.50) is scientifically valid — it means deviation scores from this DVAE do not discriminate HC from OCD.

## Rules

1. You may ONLY edit `train.py`. Never edit `prepare.py`, `program.md`, `eval_test.py`, or `decisions.md` format.
2. `train.py` MUST print exactly one line matching `val_auc=X.XXXXXX` and one line matching `val_auc_std=X.XXXXXX`.
3. Use `get_selection_data()` and `cross_validate_model()` from `prepare.py`. Never implement your own data loading or cross-validation.
4. Never import or call `get_holdout_data()` or `get_selection_data_no_hc_val()`. The holdout set is off-limits.
5. All feature transformations (PCA, scaling, feature selection) MUST be fitted on training folds only. Use `sklearn.pipeline.Pipeline` (or `imblearn.pipeline.Pipeline` for SMOTE). Never call `.fit()` on the full X before passing to `cross_validate_model()`.
6. For PyTorch models: subclass `sklearn.base.BaseEstimator` and `sklearn.base.ClassifierMixin`. Implement `get_params()`, `set_params()`, `fit()`, `predict()`, `predict_proba()`. This is required for `cross_val_score` to clone your estimator correctly.
7. Time limit: 5 minutes per run. If your script takes longer, it is killed.
8. Only use packages listed in `pyproject.toml`: scikit-learn, xgboost, lightgbm, torch, imbalanced-learn, pandas, numpy, matplotlib.

## Loop Protocol (11-step cycle)

1. Read `train.py`, `results.tsv`, and `decisions.md` (if they exist) to understand current state and what has been learned so far.
2. **Formulate a hypothesis:** State WHY a specific change should improve AUC, grounded in what previous experiments revealed.
3. Edit `train.py` with the change.
4. `git add train.py && git commit` with a multi-line message: first line = short description, body = hypothesis and reasoning.
5. Run: `timeout 300 uv run train.py 2>&1` — capture stdout+stderr.
6. Parse `val_auc=` and `val_auc_std=` from stdout.
7. Decision:
   - If `val_auc` > best so far → **KEEP** the commit. Update best.
   - If `val_auc` <= best, script crashed, or timed out → `git reset --hard HEAD~1` to **REVERT**.
8. Append to `results.tsv` (tab-separated): `experiment_num \t timestamp \t hypothesis \t change_description \t val_auc \t val_auc_std \t kept \t cumulative_best`
9. **Append to `decisions.md`** using this format:
   ```
   ## Experiment N: [short title]
   **Hypothesis:** [Why this change should improve AUC — the reasoning, not just the action]
   **Change:** [What was modified in train.py]
   **Result:** val_auc=X.XXXXXX (±Y.YYYYYY) | best=Z.ZZZZZZ | KEPT/REVERTED
   **Lesson:** [What this result tells us about the data/problem]
   ```
10. Check stopping criteria: if **10 consecutive experiments with no improvement** OR **30 total experiments** → STOP and print summary. Otherwise → repeat from step 1. *(Note: these are verification-run limits. For a full run, the user will update to 30 consecutive / 200 total.)*
11. When stopping: print a final summary of key findings — which model families worked best, which features mattered, what the results suggest about HC vs OCD separability.

## Important: Do NOT pause to ask the human if you should continue. Run the full loop autonomously.

## Experiment Ideas (organized by category)

### Feature Selection (try early — signal may be in a subset)
- mu-only features (20 features): `deviation_mu0`–`deviation_mu19`
- logvar-only features (20 features): `deviation_logvar0`–`deviation_logvar19`
- Mutual information-based selection (`SelectKBest` with `mutual_info_classif`)
- Chi2-based selection (requires non-negative features — use absolute deviations)
- Recursive Feature Elimination (RFE) with LogReg or RF as base
- L1-based selection (LogReg with `penalty='l1'`, select non-zero coefficients)
- Absolute values of deviations as features
- Per-feature t-test ranking (`SelectKBest` with `f_classif`)

### Classical ML
- LogisticRegression (L1, L2, ElasticNet — vary C from 0.001 to 100, solver='saga')
- SVM (RBF, linear, poly — vary C and gamma)
- RandomForest (vary n_estimators 50-500, max_depth None/5/10/20, min_samples_leaf)
- GradientBoosting (vary n_estimators, learning_rate, max_depth)
- XGBoost (vary eta, max_depth, subsample, colsample_bytree, scale_pos_weight)
- LightGBM (vary num_leaves, learning_rate, feature_fraction, is_unbalance=True)
- AdaBoost (vary n_estimators, learning_rate, base estimator)
- KNN (vary n_neighbors 3-21, weights='distance', metric)
- sklearn MLPClassifier (vary hidden_layer_sizes, activation, alpha)

### Neural Networks (PyTorch)
- Custom MLPs (2-4 layers, widths 32-256)
- Dropout 0.1-0.5, batch normalization
- LeakyReLU, GELU, SiLU activations
- AdamW with weight decay 1e-4 to 1e-2
- Learning rate schedules (cosine annealing, step decay)
- Early stopping on validation loss
- Must wrap in sklearn-compatible class (see Rule 6)

### Feature Engineering (via Pipeline — fit on train folds only!)
- PCA (vary n_components 5-30)
- Interaction terms: mu_i × logvar_i for same dimension (20 extra features)
- L2 norm of full deviation vector as additional feature
- Polynomial features (degree 2, on selected features only — avoid explosion)
- StandardScaler before certain models (SVM, KNN, neural networks)

### Ensembles
- VotingClassifier combining top models (soft voting)
- StackingClassifier with LogReg meta-learner
- Blending predictions from different feature subsets

### Class Imbalance Handling
- `class_weight='balanced'` (baseline approach)
- SMOTE via `imblearn.pipeline.Pipeline` (careful: apply within CV folds only)
- `scale_pos_weight` for XGBoost/LightGBM
- Threshold optimization (find optimal probability threshold for classification)

## Tips

- Start simple (LogReg, RF baselines), then explore.
- With ~14% HC / ~86% OCD and 40 features, **regularization and class weighting are critical**.
- Try feature selection early — the signal may be concentrated in a few features.
- Gradient boosting (XGBoost, LightGBM) often excels on tabular data at this scale.
- If a direction looks promising (e.g., L1-selected features), do fine-grained tuning in that neighborhood.
- Don't waste experiments on tiny hyperparameter tweaks — make meaningful, hypothesis-driven changes.
- The `decisions.md` lessons are your memory between experiments. Read them before proposing the next change.
