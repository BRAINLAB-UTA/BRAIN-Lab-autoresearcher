# Autonomous Experimentation Loop

## Task

Maximize `val_auc` for HC vs OCD classification using deviation scores from a normative DVAE brain imaging pipeline. The goal is to find how far we can push classification performance using the full set of deviation features.

## Phase 0: Research Context & Baselines

Before running any experiments:

1. **Read `research_context.md`** (provided by the researcher). This contains domain knowledge, expected performance ranges, and ML priors for this problem. It is a reference document — read it, do not modify it. If `data/papers/` contains PDFs, read those too.

2. **Run baselines first** (Experiments 0–2). Establish the floor and a strong simple baseline before tuning. Note the observed `val_auc_std` — this is your noise reference.

## Data Context

- **Features:** 40 z-scored deviation scores (`deviation_mu0`–`deviation_mu19`, `deviation_logvar0`–`deviation_logvar19`) from a VAE trained on healthy controls only
- **Selection set:** ~157 HC + ~970 OCD (**~14% HC / ~86% OCD** — heavily imbalanced)
- **Features are already z-normalized** relative to HC training statistics
- **Signal is expected to be weak** (AUC 0.55–0.65 range). Deviation distributions are nearly identical across HC and OCD. A null result (AUC ~0.50) is scientifically valid — it means deviation scores from this DVAE do not discriminate HC from OCD.

## Rules

1. You may ONLY edit `train.py`. Never edit `prepare.py`, `program.md`, or `eval_test.py`.
2. `train.py` MUST print exactly one line matching `val_auc=X.XXXXXX` and one line matching `val_auc_std=X.XXXXXX`.
3. Use `get_selection_data()` and `cross_validate_model()` from `prepare.py`. Never implement your own data loading or cross-validation.
4. Never import or call `get_holdout_data()` or `get_sensitivity_data()`. The holdout set is off-limits.
5. **Use all 40 deviation features.** Do not drop features or do feature selection — the goal is to test how well classifiers can separate HC from OCD given the full deviation profile. Feature engineering that *adds* information (e.g., interaction terms, absolute values as extra columns) is allowed via Pipeline.
6. All feature transformations (PCA, scaling, added features) MUST be fitted on training folds only. Use `sklearn.pipeline.Pipeline` (or `imblearn.pipeline.Pipeline` for SMOTE). Never call `.fit()` on the full X before passing to `cross_validate_model()`.
7. For PyTorch models: subclass `sklearn.base.BaseEstimator` and `sklearn.base.ClassifierMixin`. Implement `get_params()`, `set_params()`, `fit()`, `predict()`, `predict_proba()`. This is required for `cross_val_score` to clone your estimator correctly.
8. Time limit: 5 minutes per run. If your script takes longer, it is killed.
9. Only use packages listed in `pyproject.toml`: scikit-learn, xgboost, lightgbm, torch, imbalanced-learn, pandas, numpy, matplotlib.

## Loop Protocol (11-step cycle)

1. Read `train.py`, `results.tsv`, and `decisions.md` (if they exist) to understand current state and what has been learned so far.
2. **Formulate a hypothesis:** State WHY a specific change should improve AUC, grounded in what previous experiments revealed.
3. **Information gain check (MANDATORY).** Before editing, write:
   - "If this works, I learn: ___"
   - "If this fails, I learn: ___"
   If both answers are "nothing new" or "confirms what I already know" → **skip this experiment** and go back to step 2 with a different idea. This is the most important rule in the protocol.
4. Edit `train.py` with the change.
5. `git add train.py && git commit` with a multi-line message: first line = short description, body = hypothesis and reasoning.
6. Run: `uv run train.py 2>&1 | tail -20` — capture the metric and any errors without flooding context.
7. Parse `val_auc=` and `val_auc_std=` from stdout.
8. Decision:
   - If `val_auc` > best so far → **KEEP** the commit. Update best.
   - If `val_auc` <= best, script crashed, or timed out → `git reset --hard HEAD~1` to **REVERT**.
9. **After the keep/revert decision**, append to `results.tsv` (tab-separated): `experiment_num \t timestamp \t hypothesis \t change_description \t val_auc \t val_auc_std \t kept \t cumulative_best`. Do NOT `git add` this file — it is gitignored.
10. **After the keep/revert decision**, append to `decisions.md` using this format. Do NOT `git add` this file — it is gitignored:
    ```
    ## Experiment N: [short title]
    **Hypothesis:** [Why this change should improve AUC — the reasoning, not just the action]
    **Info gain:** [If works, I learn: ___ / If fails, I learn: ___]
    **Change:** [What was modified in train.py]
    **Result:** val_auc=X.XXXXXX (±Y.YYYYYY) | best=Z.ZZZZZZ | KEPT/REVERTED
    **Lesson:** [What this result tells us about the data/problem]
    ```
11. Check stopping criteria: if **10 consecutive experiments with no improvement** OR **30 total experiments** → STOP and print summary. If you encounter the **same error 3 times in a row**, STOP and report the error. Otherwise → repeat from step 1. *(Note: these are verification-run limits. For a full run, the user will update to 30 consecutive / 200 total.)*
12. When stopping: print a final summary of key findings — which model families worked best, what the results suggest about HC vs OCD separability, and what directions remain unexplored.

## Important: Do NOT pause to ask the human if you should continue. Run the full loop autonomously.

## Experiment Strategy

Follow this phased approach to ensure broad coverage before deep tuning:

### Phase 1: Baselines (Experiments 1–5)
Establish baseline AUC for major classifier families, all with `class_weight='balanced'` (or equivalent):
- LogisticRegression (L2, default C)
- SVM linear kernel
- XGBoost (`scale_pos_weight` for imbalance)
- LightGBM (`is_unbalance=True`)
- sklearn MLPClassifier (1 hidden layer)

The initial RF baseline (experiment 0) is already committed.

### Phase 2: Tune the best direction (Experiments 6–15)
Take the top 2–3 performers from Phase 1 and tune hyperparameters:
- **Regularization strength** (C, alpha, learning_rate, max_depth) — this matters most with 40 features and ~1100 subjects
- **Class imbalance handling** (class_weight, scale_pos_weight, SMOTE via `imblearn.pipeline.Pipeline`)
- **Model-specific knobs** (n_estimators, num_leaves, subsample, colsample_bytree, etc.)

### Phase 3: Architectures and ensembles (Experiments 16–25)
- GradientBoosting variants with different depth/rate combos
- sklearn MLPClassifier with varying architectures (2–3 layers, different widths)
- PyTorch MLPs with dropout, batch norm, weight decay
- VotingClassifier or StackingClassifier combining top models

### Phase 4: Feature augmentation (Experiments 26–30)
Only if there's still headroom:
- Add interaction terms (mu_i × logvar_i) as extra columns alongside originals
- Add absolute deviation values as extra columns
- PCA as preprocessing (keep all 40 dims but rotate)
- StandardScaler before distance-based models (SVM RBF, KNN)

## Tips

- With ~14% HC / ~86% OCD and 40 features, **regularization and class weighting are critical**.
- Gradient boosting (XGBoost, LightGBM) often excels on tabular data at this sample/feature ratio.
- If a direction looks promising, do fine-grained tuning in that neighborhood before moving on.
- Don't waste experiments on tiny hyperparameter tweaks — make meaningful, hypothesis-driven changes.
- The `decisions.md` lessons are your memory between experiments. Read them before proposing the next change.
- If AUC is near 0.50 after Phase 1, the signal is very weak — note this in your summary rather than spending all 30 experiments trying to squeeze noise.
