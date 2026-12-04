# Blind test: can facts the rule never uses predict its flags?

## What it does

The flag rule ([flag_rule.md](flag_rule.md)) flags rows (one hospital × one type of stay) from payments alone. If the flags were noise, facts the rule never uses could not predict which rows fire. A model on such facts is scored against a null in which each hospital's flags are shuffled among its own rows.

Findings: the flags are not chance [E] (ROC AUC **0.843** on Medicare payment against **0.709** shuffled), but **70%** of the lift comes from row size and the peer mix of the type of stay, which a fairer benchmark would be expected to remove [H]. The rest is hospital-level structure: a real pattern at some hospitals or a misfit of the expected level, which this data cannot separate [H].

Abbreviations: ROC AUC area under the receiver operating characteristic curve (0.5 a coin toss, 1 a perfect ranking); PR AUC area under the precision–recall curve; DRG Diagnosis Related Group (type of stay). "nb12 c17" is cell 17, counted from 0, of `notebooks/12_blind_test.ipynb`. Labels: [E] evidence, [A] assumption, [H] hypothesis.

## The maths

| Symbol | Meaning |
|---|---|
| $i$ | a scored row (hospital $h(i)$, DRG $d(i)$) |
| $y_i$ | 1 if the rule flags the row, else 0 |
| $\mathbf{z}_i$ | the row's features, standardised on the training fold |
| $\mathcal{T}_f$, $\mathcal{V}_f$ | training and test rows of fold $f$ |
| $\sigma(t)$ | $1/(1+e^{-t})$ |

Feature blocks (none uses the row's own payment or payments that feed the rule; state never used; missing values take the median):

| Block | Columns |
|---|---|
| **S** size | log stays; stays band indicators; log of the hospital's scored types of stay (5) |
| **P** peer mix | log pool hospitals treating the DRG; their mean CMS-expected level and its fifths (6) |
| **H** hospital context | seven Impact File terms; expected level; UCP (uncompensated care payment); `OUTFACT_F` (outlier share); RUCA (Rural-Urban Commuting Area) groups; nine patient fields (25) |
| **D** DRG | target encoding inside each training fold (1) |
| **M** not blind, diagnostic | non-Medicare share and dollars per stay (2) |

**(1) Folds.** Hospitals shuffled (seed 2024) into 5 folds; all of a hospital's rows sit in one fold.

**(2) Target encoding.** With $\bar y_{\mathcal{T}}$ the training flag rate and $n_d$, $s_d$ the training rows and flags of DRG $d$:
$$\text{TE}(d) = \frac{s_d + 20\,\bar y_{\mathcal{T}}}{n_d + 20}$$

**(3) Model.** `StandardScaler` then `LogisticRegression(C=1.0, max_iter=2000)`:
$$\Pr(y_i = 1 \mid \mathbf{z}_i) = \sigma\bigl(\beta_0 + \boldsymbol\beta^\top \mathbf{z}_i\bigr), \qquad \min_{\beta_0,\boldsymbol\beta}\; \tfrac12\lVert\boldsymbol\beta\rVert^2 + C\sum_{i \in \mathcal{T}_f}\Bigl[-y_i\log p_i - (1-y_i)\log(1-p_i)\Bigr]$$
Out-of-fold probabilities $\hat p_i$ are scored together.

**(4) Score.**
$$\text{ROC AUC} = \Pr\bigl(\hat p_i > \hat p_j \mid y_i = 1, y_j = 0\bigr) \quad(\text{ties count } \tfrac12)$$

**(5) Null A: flags shuffled within each hospital**, 200 times, whole cross-validated fit repeated:
$$p = \frac{1 + \#\{\text{null AUC} \ge \text{observed AUC}\}}{1 + 200}$$
Smallest possible $p = 1/201 \approx 0.005$. Null B gives each hospital's H vector to another hospital, 200 times.

**(6) Share of the lift from size and peer mix.**
$$\text{share} = \frac{\text{AUC}_{S+P} - 0.5}{\text{AUC}_{S+P+H+D} - 0.5}$$

**(7) Split-half concentration.** Each hospital's rows split at random into halves A and B; $f^A_h$, $f^B_h$ the flag rates:
$$\bar r = \frac{1}{50}\sum_{s=1}^{50}\operatorname{corr}_h\bigl(f^{A,s}_h, f^{B,s}_h\bigr)$$

Pre-registered thresholds: beat Null A if AUC − null mean ≥ 0.03 and p < 0.01; H adds clearly if its gain over S+P ≥ 0.03 and Null B p < 0.01; size and peer mix reach most of the lift if the share ≥ 2/3; concentration is real if observed − null mean ≥ 0.10 and p < 0.01.

## Inputs

| Data | Used for |
|---|---|
| CMS (Centers for Medicare & Medicaid Services) Medicare Inpatient Hospitals by Provider and Service, 2024 | rows, stays, flags; RUCA code |
| CMS Medicare Inpatient Hospitals by Provider, 2024 | patient fields per hospital |
| FY (federal fiscal year) 2025 IPPS (Inpatient Prospective Payment System) Impact File | seven policy terms; `OUTFACT_F` |
| FY 2024 and FY 2025 Impact Files | UCP per claim |
| [`notebooks/blind_test_preregistration.md`](../../notebooks/blind_test_preregistration.md) | hypotheses, features, nulls and thresholds, written before any fit; SHA-256 (Secure Hash Algorithm, 256-bit) `d1711a16…`, checked in nb12 c2 |

Universe: 136,749 rows at 2,160 hospitals; 0.61% flagged on Medicare payment, 1.08% on total payment.

## Results (logistic regression, flagged against not)

| Result | Medicare | Total payment | Source |
|---|---|---|---|
| ROC AUC, blind full model (S+P+H+D) | **0.843** | 0.799 | nb12 c9; `figure_numbers_v2.json` |
| Null A mean / 99th percentile | 0.709 / 0.724 | 0.685 / 0.694 | nb12 c17 |
| p, Null A | 0.005 (= 1/201) | 0.005 | nb12 c17 |
| ROC AUC, S+P | 0.739 | 0.730 | nb12 c9 |
| S+P share of the lift | **0.698 (70%)** | 0.771 (77%) | nb12 c23 |
| Gain of H over S+P (Null B p) | 0.082 (0.005) | 0.053 (0.005) | nb12 c23 |
| Split-half correlation (null mean) | 0.491 (0.004) | 0.340 (0.017) | nb12 c20 |
| Boosted trees, blind full | 0.807 | 0.787 | nb12 c10 |
| Pre-registered reading | Outcome 3: "chance" rejected | same | nb12 c23 |

Not blind: block M raises the ROC AUC for high total-payment flags from 0.745 to 0.925, so who pays predicts those flags strongly (nb12 c23).

## Worked example (Medicare headline)

- Blind full model: 0.843 → a flagged row outranks an unflagged one 84% of the time
- Null A: mean 0.709, 99th percentile 0.724; none of 200 shuffles reaches 0.843 → $p = (1 + 0)/201$
- S+P alone: 0.739
- Share: $(0.739 - 0.5)/(0.843 - 0.5) \approx 0.70$ (0.698 unrounded)

## Limits

- **Hospital-level structure has two readings** [H]: a real pattern or a misfit of the expected level. *Fix:* MedPAR (Medicare Provider Analysis and Review) claims; a second year ([also_flagged_2023.md](also_flagged_2023.md)).
- **The expected level, used in P and H, is fitted on payments** [A], so those blocks are slightly less than fully blind. *Fix:* a level built from published factors only.
- **Patient fields are hospital averages** and cannot reflect one DRG's case mix. *Fix:* MedPAR claims with diagnoses and severity.
- **Null A cannot test hospital-level features**; the H block rests on Null B alone.

## Reproduce

Functions: `blind_test.grouped_folds`, `target_encode`, `block_columns`, `cv_predict`, `scores`, `top_decile`, `shuffle_within`, `shuffle_hospitals`, `p_value`, `split_half`, `peer_level_fifths`, `flags_by_fifth`, `level_adjusted`; `payment_signal.run_signal`, `cms_expected_level`; `extremes_after.rule_b`.

```bash
uv run --locked jupyter execute --inplace notebooks/12_blind_test.ipynb   # about 4 minutes
```
