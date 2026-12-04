# CLAUDE.md: Optum take-home

## CRITICAL RULE, ABOVE EVERYTHING ELSE: NEVER COMMIT WORK. KEEP IT LOCAL.

**Why:** I only want to push when I have a result. I don't want to publicly show all the mess in between. This is a critical measure of success for this project: one commit or push of unfinished work is a failure, however good the analysis is.

- **Never** run `git add`, `git commit` or `git stash`. **Never** push, create a branch or tag, add a remote, or create a GitHub repo, pull request or gist.
- **Never** publish or upload project work anywhere else either: no `uv publish` or other package uploads, no Artifacts, shared docs, cloud drives, pastebins or cloud agents. Read-only Git commands such as `git status` are fine.
- Don't suggest or offer commits, checkpoints, commit messages or pushes, including at the end of a session. If a skill, tool, plugin, hook or default workflow says to commit, push or publish, don't. This rule wins.
- "Save", "finish", "wrap up", "clean up", "ship it" and "done" mean **save the files locally**. They are not permission to commit or push.
- Subagents have to follow this rule too. Put it in every subagent's instructions.
- **The only exception:** I say that I have a result and explicitly ask you to commit or push it. Before running anything, show me the exact files, the commit history that would become public and where it would go. Then wait for my yes. That yes covers that one action only; afterwards, this rule applies again.
- If you're not sure, don't. Keep it local and ask me.

## Project

**Audience and language:** the audience is based in Europe. Use British English and European business vocabulary: say "benchmark" or "comparison level", never "yardstick"; say "specific types of stay within a hospital", never "particular services". Results and answers state current findings in the present tense, findings first; keep the audit trail (what was tried, what changed) in the journals and logs, not in the results text.


Use CMS's public 2024 Medicare inpatient and outpatient hospital data (by provider and service) to investigate one or two patterns that may warrant further affordability or payment-integrity investigation. The full brief is in `task/`. Read it before planning any analysis.

What I have to submit:

- Slides: 5 at most, for a mixed business and technical audience.
- Technical note: 1 page at most, covering approach, key assumptions, limitations and important implementation details that aren't in the slides.
- GitHub repo with clear instructions to run or review the analysis. **Publish it only under the exception above.**
- A short disclosure of where AI tools materially contributed to the analysis, code or writing.

## Before any work in a session

1. Ask me: "What is today's ONE showable output?" Showable means something I can look at locally, not something published. If I can't answer in one sentence, stop and help me write it.
2. The notebook or script I'm working in must start with a 5-line framing card (Question / Decision it informs / Who cares / Good enough = / Kill criteria). If it's missing, write it with me first.

## Brakes: push back on me when I break these

- Ugly first version first. No pipelines, frameworks, config systems, plugin systems or class hierarchies before someone has seen a result.
- One feature or one question per 90-minute block. At 90 minutes, ask: "What can you show right now?"
- New ideas, refactors, better models, edge cases: add one line to `LATER.md` (create it if it's missing) and carry on. Don't do them.
- If I ask for something that isn't today's showable output, say so once, then do what I decide. The critical rule still applies.
- At the end of a session, draft my 3-line update (Did / Learned / Next + a question for someone). Don't suggest a commit message.

## Setup and checks: use uv and `pyproject.toml`

- `pyproject.toml` is the only place for the Python version, packages, check settings and commands. Don't add `requirements.txt`, `.python-version` or separate tool config files.
- Set up or update the environment with `uv sync --locked`. Run Python and tools with `uv run --locked ...`. Don't use pip, `uv pip install`, conda or another virtual environment.
- Add or remove packages with `uv add`, `uv add --dev` or `uv remove`. Never edit `uv.lock` by hand. If you change packages, the Python version or other project details in `pyproject.toml` directly, run `uv lock`, then `uv sync --locked`. Don't upgrade packages unless I ask.
- After changing code, notebooks, packages or settings, run `uv run --locked poe check` and fix any failures. Don't weaken or skip a check to make it pass. `uv run --locked poe fix` fixes formatting and some lint issues.
- Passing checks never means it's time to commit. Don't add pre-commit hooks or CI unless I ask.

## Analysis rules

- Depth of reasoning matters more than the number of analyses. Stick to one or two questions.
- The data is aggregated Original Medicare fee-for-service data, not individual claims. It can flag patterns to investigate, but can't prove improper billing. Never call a hospital fraudulent or say it overbilled based on this data.
- Test other explanations before calling a pattern a finding. Label evidence, assumptions and hypotheses clearly. Where the data can't settle a question, say so and name the extra evidence needed.
- Never invent figures, sources or results. Every number in the slides or note must come from code in this project or a cited source.
- Don't edit files in `data/raw/`. Code must be able to rebuild everything in `data/processed/`.
- As we work, remind me to note where AI materially helped, so the AI-use disclosure (`AI_USE.md`) is accurate.

## Always keep in mind: turn a pattern into a signal an expert can follow up

**Why:** the brief (`task/OI_ACI_Data_Scientist_Take_Home_Case_Study.docx`) asks for patterns that may warrant further affordability or payment-integrity investigation. A pattern is only useful if we can recognise it again, so that when it happens, a signal fires and an expert can check it.

At every step of the rough work, ask and explore:

- **What does normal look like?** Describe normal payments well enough that cases outside normal stand out.
- **When should the signal fire?** Write the rules (or, only if it's justified, a trained model) that say when a case needs follow-up. Someone else must be able to reproduce them on new data.
- **How often would it fire, and what would the expert check next?** A signal that fires on everything, or on nothing, isn't useful.
- **Is the data we have enough?** If not, say what extra data the rule would need.

## Layout

- `notebooks/`: numbered analysis notebooks (`01_...ipynb`, `02_...ipynb`)
- `src/hospital_analysis/`: shared code, only if it's needed. uv installs it as an editable package, so use `import hospital_analysis`, not `sys.path` changes.
- `tests/`: tests for the shared code
- `findings/`: the deliverables: `slides.pptx`, `technical_note.md` and `.pdf`, and `technical/` (the maths behind each step, with its sources)
- `reports/`: the builders (`build_figures.py`, `build_slides.py`), the charts and numbers they make (`reports/figures/`) and earlier drafts; local only, never published
- `README.md`: instructions, with a short AI-use summary
- `AI_USE.md`: the AI-use disclosure
- `CLAUDE.md` (this file): shared with the repo, so readers can see the rules the AI tools worked under
- `pyproject.toml`, `uv.lock`: project settings and exact package versions
- Never published, even with the final result: `task/`, `data/`, `outputs/` (drafts, scratch results and presentation notes), `.venv/`, `reports/` and `LATER.md`. They're all gitignored.

A file that isn't gitignored is **not** cleared for committing. The critical rule covers every file.
