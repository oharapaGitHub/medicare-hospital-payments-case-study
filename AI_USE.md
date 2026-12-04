# AI [artificial intelligence] use

## In short
- **The initial exploration and the hunches were mine.** I set out the first hunches about where payment patterns might warrant investigation. The analysis started from these.
- **I drove and controlled the research.** deciding what to investigate, which sources and data to use, and when a result was good enough.
- **I made every decision about direction**, and I'm responsible for the reasoning and the results.

## Where AI contributed
- **Code:** every notebook, the shared package in `src/hospital_analysis/`, the tests in `tests/`, and the scripts that build the slides and their charts. The code was written test first and run under my direction. Every number in the slides and the technical note is printed or asserted by code, and `uv run --locked poe check` runs the full test suite. Code was generated using local Software Factory, with Claude Code as the harness.
- **Background checks, reviews and critiques:** at my request, AI ran background checks on Medicare payment rules (IPPS [Inpatient Prospective Payment System] factors, rural special statuses, uncompensated care payments, the 2024 code changes) and the business context. A payment expert should confirm the legal references cited for the rural rules. Separate AI reviewer agents checked the notebooks, charts, slides, technical note and results pages for UX [user experience], HCI [human–computer interaction], statistics and technical writing, audited individual steps and critiqued the whole project. Each finding was fixed or recorded as a limitation.
- **Blind test:** at my request, AI wrote a pre-registration (hypotheses, features, metrics, null tests and how each outcome would be read) and hashed it before any model was fitted. It then ran notebook 12 and applied the verdict as written.
- **Writing:** I gave the outline and the proposal for the notebook text, the README, the slides and the technical note. AI then wrote a first draft, which I reviewed and edited; the storyline and the final wording are mine.


