---
description: Automatically commit significant project changes with short, clear titles.
---

# Git Auto-Commit Rule

- After completing each significant change to this project (e.g., new feature, module, tab, model update, training script, bug fix, refactor, or dependency/config update), stage and create a local git commit automatically without waiting to be asked.
- Skip committing after trivial edits (e.g., a single typo or minor formatting tweak) or broken/incomplete work; verify changes first.
- Check `git status` and staged files before committing; never commit secrets, credentials, or unwanted local artifacts (such as `.env`, `kaggle.json`, caches, or `wandb/`).
- Use a short, clear, imperative commit title (around 50 characters, max 72) explaining what the commit contains.
- Never run `git push`, amend existing commits, or rewrite history unless explicitly asked.
