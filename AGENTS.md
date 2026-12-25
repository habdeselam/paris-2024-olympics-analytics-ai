---
description: Automatically commit significant project changes with short, clear titles.
---

# Git Auto-Commit Rule

- After completing each significant change to this project (e.g., new feature, module, tab, model update, training script, bug fix, refactor, or dependency/config update), stage and create a local git commit automatically without waiting to be asked.
- Skip committing after trivial edits (e.g., a single typo or minor formatting tweak) or broken/incomplete work; verify changes first.
- Check `git status` and staged files before committing; never commit secrets, credentials, or unwanted local artifacts (such as `.env`, `kaggle.json`, caches, or `wandb/`).
- Use a short, clear, imperative commit title (around 50 characters, max 72) explaining what the commit contains.
- Never run `git push`, amend existing commits, or rewrite history unless explicitly asked.

# W&B Naming & Hygiene Rule

- **Never allow random W&B names:** Every Weights & Biases object that supports a name MUST be given an explicit, descriptive, human-readable name.
  - **Runs:** Always pass explicit `name`, `job_type`, `group`, and `tags` to `wandb.init(...)` (e.g., `dataset-v1-build`, `baseline-logreg-cv5`, `sweep-lgbm-trial-01`).
  - **Sweeps:** Always set `"name"` in the sweep config, and name child runs deterministically inside the sweep agent.
  - **Artifacts & Registered Models:** Always use clear descriptive `name`, `type`, `description`, and meaningful aliases (e.g., `paris-2024-clean-dataset`, `athlete-medal-lgbm`).
  - **Logged Tables, Media & Charts:** Always use clear, structured metric/table keys (e.g., `eval/confusion_matrix`, `inference/live_predictions`).
- Enforce non-empty names in `src/mlops/` wrappers (raise `ValueError` if missing or empty).
- Project default: `WANDB_PROJECT=paris-2024-olympics-analytics-ai`. Never commit `.env` or print `WANDB_API_KEY`.
