# Autoresearch

Autonomous hypothesis-driven ML experimentation powered by AI agents.

An AI coding agent runs a structured experimentation loop: it reads the current state, formulates a hypothesis, edits the model code, commits, runs, evaluates, and keeps or reverts the change. Every decision is logged with its reasoning and what was learned. The framework handles the bookkeeping so the agent can focus on scientific reasoning.

## How It Works

Before starting, the agent reads `research_context.md` — a researcher-provided document with domain knowledge, expected performance ranges, and ML priors. Then it runs baselines to establish the floor.

The agent executes a 12-step loop until a stopping criterion is met:

```
 1. Read current state        (train.py, results.tsv, decisions.md)
 2. Formulate hypothesis      (why a specific change should improve the metric)
 3. Information gain check    (what do I learn if this works? if it fails?
                               if both answers are "nothing new" → skip it)
 4. Edit train.py             (the only mutable file)
 5. Git commit                (with hypothesis in commit message)
 6. Run experiment            (uv run train.py)
 7. Parse result              (extract val_auc from stdout)
 8. Keep or revert            (if improved → keep; otherwise → git reset --hard)
 9. Log to results.tsv        (tab-separated experiment record)
10. Log to decisions.md       (hypothesis, info gain, change, result, lesson)
11. Check stopping criteria   (N consecutive failures or M total experiments)
12. Repeat from step 1
```

Step 3 is the key addition over a naive loop. It forces the agent to justify each experiment before running it: "If this works, I learn ___. If this fails, I learn ___." Experiments where both answers are "nothing new" get skipped. This prevents the agent from grinding a flat optimization surface — the failure mode observed in early runs.

Git history tracks only successful experiments. Failed experiments are reverted but preserved in `results.tsv` and `decisions.md` as a complete decision trail.

## Architecture

Five files with clear separation of concerns:

| File | Role | Who modifies it |
|------|------|----------------|
| `program.md` | The protocol: task definition, rules, loop steps, stopping criteria | You (once, to define your problem) |
| `research_context.md` | Domain knowledge, expected performance, ML priors, key references | You (once, to provide research context) |
| `prepare.py` | Frozen infrastructure: data loading, cross-validation, train/val/test splits, metric computation | You (once, to connect your data) |
| `train.py` | The mutable experiment file. Must print the target metric to stdout. | The AI agent (iteratively) |
| `eval_test.py` | Post-loop holdout evaluation with bootstrap CIs and sensitivity analysis | You (once, optional) |

Supporting files:
- `results.tsv` — machine-readable experiment log (gitignored)
- `decisions.md` — human-readable decision journal with hypotheses and lessons (gitignored)
- `pyproject.toml` — dependencies and allowed packages
- `CLAUDE.md` — brief instructions for the AI agent
- `data/papers/` — optional directory for reference PDFs the agent can read

## Adapting to Your Project

The framework is task-agnostic. To apply it to a different ML problem:

### 1. `research_context.md` — Provide domain context

Fill in the template with what you know about the problem: expected performance range from the literature, what the features represent, which methods are known to work or fail. The agent reads this before starting — it's the difference between an informed search and a blind one.

### 2. `prepare.py` — Connect your data

Replace the data loading functions. Keep the interface:
- `get_selection_data()` returns `(X, y, feature_names)` for model selection
- `cross_validate_model(estimator, X, y)` returns a dict with your target metric
- `get_holdout_data()` returns `(X_holdout, y_holdout)` for final evaluation

The key constraint: selection and holdout data must be strictly separated, and the agent must never access holdout data during the loop.

### 3. `program.md` — Define your problem

Update these sections:
- **Task**: What metric to maximize (or minimize), and why
- **Data context**: Feature count, sample size, class balance, known properties
- **Rules**: Which file the agent can edit, allowed packages, time limits
- **Experiment strategy**: Phased plan (baselines → tuning → architectures → augmentation)
- **Stopping criteria**: How many consecutive failures before stopping

### 4. `train.py` — Set your baseline

Write a minimal working model as the starting point. The agent will iterate from here. Requirements:
- Import data and evaluation from `prepare.py`
- Print exactly `val_auc=X.XXXXXX` (or your chosen metric name)
- Must be runnable via `uv run train.py`

### 5. `eval_test.py` — Adjust holdout evaluation (optional)

Modify to match your evaluation needs: different metrics, different sensitivity checks, different visualization.

## Case Study: OCD Classification from Brain Imaging

This repository includes a complete worked example: classifying healthy controls (HC) vs. OCD patients using 40 deviation scores from a normative Denoising Variational Autoencoder trained on resting-state fMRI connectivity.

The agent ran **58 experiments** autonomously and discovered:

- **Signal is linear** — every nonlinear model (Random Forest, XGBoost, LightGBM, SVM RBF, MLP) underperformed logistic regression
- **Signal is sparse** — L1 regularization monotonically improved over L2, indicating only a subset of latent dimensions carry discriminative information
- **The VAE helps** — 40 latent deviation features (AUC 0.61) outperformed 14,878 raw connectivity features (AUC 0.56), confirming normative modeling extracts useful signal
- **The classifier is not the bottleneck** — after exhausting all model families, regularization schemes, feature transformations, and ensemble methods, the ceiling is in the upstream feature extraction

Best model: `LogisticRegression(C=1.0, l1_ratio=1.0, solver='liblinear', class_weight='balanced')` — val_auc = 0.610, holdout AUC = 0.569 (95% CI: 0.519–0.618).

## Quickstart

```bash
# Install dependencies
uv sync

# Run the current best model
uv run train.py

# Run holdout evaluation
uv run eval_test.py

# Start the autonomous loop:
# Open Claude Code in this directory and tell it:
# "Read program.md and begin the autonomous experimentation loop."
```

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) for dependency management
- An AI coding agent ([Claude Code](https://docs.anthropic.com/en/docs/claude-code), or any agent that can edit files, run commands, and use git)

## License

MIT
