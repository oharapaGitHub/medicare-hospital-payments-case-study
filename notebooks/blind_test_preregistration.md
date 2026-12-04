# Blind test of the rule B flags: pre-registration

Written: 2026-12-03 14:52 GMT, before any model is fitted and before any result is seen. This file is not changed afterwards. Any deviation is recorded in notebook 12, in its own "Deviations" section.

## Question

Can features that rule B never uses predict which rows rule B flags? If yes, which features: noise and peer composition (the critique's F1 and F2, outputs/critiques/critique-2026-12-03-134505.md), or hospital-level context? A flag is a reason for an expert to look, never proof of a wrong payment.

## Data and labels

- Rows: loaded exactly as notebook 08 (net of uncompensated care payments (UCP), eight-term CMS (Centers for Medicare & Medicaid Services)-expected level). Labels from `payment_signal.run_signal`. Checks before any modelling: total payment 1,477 flagged (1,024 high, 453 low) at 614 hospitals; Medicare payment 828 (456 high, 372 low) at 433 hospitals.
- Universe: every row that rule B scores (every row of `extremes_after.rule_b(median run, without-extremes run)`, side "high", "low" or "normal"), separately for each signal.
- Targets, for each signal: flagged against not flagged (primary); high against the rest; low against the rest (secondary).

## Feature blocks

None uses the row's own payment, or the hospital's payments on its other rows where these feed the rule. Excluded: the payment ratio, the typical ratio, the adjusted ratios, the extremes flag.

- **S, size and noise:** log of the row's discharges; stays band (11–20, 21–30, 31–50, 51+) as indicators; log of the hospital's number of scored types of stay.
- **P, peer mix of the type of stay:** log of the number of pool hospitals treating it; mean CMS-expected level of the pool hospitals treating it; that mean's fifth (indicators).
- **H, hospital context:** the seven Impact File terms; the hospital's CMS-expected level; UCP per claim (log(1 + dollars)); outlier share (OUTFACT_F, blank as 0, plus a blank indicator); RUCA (Rural-Urban Commuting Area) group (metropolitan 1–3, micropolitan 4–6, small town 7–9, rural 10) as indicators; patient fields from the by-Provider file: average age, share aged over 84, female share, dual-eligible share, average risk score, White share, Black share, Hispanic share, average days per discharge. State is not used.
- **D, type-of-stay identity:** target encoding (smoothed mean of the target, prior weight 20 rows), fitted inside each training fold only.
- **M, diagnostic and NOT blind (uses payment fields):** the row's non-Medicare share of total payment and log(1 + non-Medicare dollars per stay), from gross payments. Tests the critique's M1 only.

[A] The CMS-expected level is a fit of hospitals' average payment ratios on the policy terms; as a hospital-level input it carries a small trace of payments (through the coefficients), accepted here as in the brief.

## Method

- Grouped 5-fold cross-validation by hospital (no hospital in both training and test), seed 2024; the same folds for every model.
- Models: logistic regression (standardised numeric features, L2 penalty C = 1, balanced classes not used) and a gradient-boosted tree model (scikit-learn HistGradientBoostingClassifier, default settings, max_iter 200, seed 2024).
- Metrics, from out-of-fold predictions: ROC AUC (area under the receiver operating characteristic curve) and PR AUC (area under the precision–recall curve, average precision), with the base rate beside PR AUC.
- Ablation: S, P, H, S+P, S+P+H, S+P+H+D ("blind full"), S+P+H+D+M.
- Importance per block: drop one block from the blind full model and refit; the fall in ROC AUC.
- Calibration: in the top tenth of out-of-fold predicted probability (blind full, logistic regression), mean predicted against observed flag rate.

## Nulls (200 permutations each, seed 2024, logistic regression, primary target only, both signals)

- **Null A, labels shuffled within hospital** (each hospital keeps its number of flags): for S+P and for the blind full model. It asks whether the features pick out which rows WITHIN a hospital fire, beyond chance. Hospital-level features keep their power under this null by construction, so Null A cannot test H.
- **Null B, H block shuffled across hospitals** (each hospital's whole H vector given to another hospital; labels and S, P untouched): the gain in ROC AUC of S+P+H over S+P, against the same gain with H shuffled. It asks whether hospital context adds beyond S+P beyond chance.
- p-value = (1 + number of null values ≥ observed) / 201.

## Test 2: split-half concentration

For each signal, split each hospital's scored types of stay at random into halves A and B (50 seeded splits). Statistic: Pearson correlation, across hospitals, between the flag rate in A and in B, averaged over the 50 splits. Null: the side label (high, low, normal) shuffled across all rows within cells of stays band × peer-level fifth (which keeps each cell's number of high and of low flags), 200 times, each with the same 50 splits. Reported for flagged, high and low.

## Thresholds (fixed now)

- A feature set "beats Null A": ROC AUC − null mean ≥ 0.03 and p < 0.01.
- "H adds clearly": ROC AUC gain of S+P+H over S+P ≥ 0.03 and Null B p < 0.01.
- "S+P reach most of the lift": (ROC AUC(S+P) − 0.5) ≥ 2/3 × (ROC AUC(blind full) − 0.5).
- "Split-half concentration beats the null": observed − null mean ≥ 0.10 and p < 0.01.
- "M1 supported": adding M raises ROC AUC by ≥ 0.03 for the total-payment high target.
- Verdicts use the logistic regression on the primary target. The boosted model is a robustness check: if it reverses a verdict, both are reported.

## How each outcome is read

1. If S+P reach most of the lift → the flags largely track noise and peer composition, which supports the critique's F1/F2. That is NOT evidence of a real pattern.
2. If H adds clearly, or the split-half concentration beats its null → the flags carry hospital-level structure. That is consistent with a real pattern [H], but equally with a remaining misfit of the CMS-expected level [H]. Both are stated; the data cannot separate them.
3. Outcomes 1 and 2 can both hold; then both are stated.
4. If no feature set beats Null A, H does not add clearly and the split-half test does not beat its null → the flags look like chance.
