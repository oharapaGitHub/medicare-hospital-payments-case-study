# Cost check: what accounts for the high flags

## What it does

The check asks how many flags from the flag rule ([flag_rule.md](flag_rule.md)) have an ordinary explanation the public data can see: the hospital's own estimated cost is just as unusual, the flag disappears once the hospital's outlier share is allowed for, or (total payment only) the gap sits in what other payers pay. Of the 456 high Medicare flags, cost accounts for **371**, the outlier share for **3**, and **82** are not accounted for. Charges are set by each hospital, so "cost high too" cannot separate costlier patients from a billing pattern.

Abbreviations: DRG Diagnosis Related Group (type of stay); CCR cost-to-charge ratio; UCP uncompensated care payments; FY federal fiscal year; IPPS Inpatient Prospective Payment System; `OUTFACT_F` a hospital's operating outlier payments as a share of its federal operating IPPS payments. "nb13 c6" is cell 6, counted from 0, of `notebooks/13_what_accounts_for_flags.ipynb`. Labels: [E] evidence, [A] assumption, [H] hypothesis.

## The maths

| Symbol | Meaning |
|---|---|
| $h$, $d$ | hospital; type of stay (DRG) |
| $n_{hd}$ | stays in the row |
| $c_{hd}$ | average covered charges per stay (gross) |
| $T_{hd}$, $M_{hd}$ | average total and Medicare payment per stay, gross (before UCP is taken off) |
| $P_{hd}$ | payment the rule scores, net of UCP |
| $\rho^{\text{op}}_h$, $\rho^{\text{cap}}_h$ | operating and capital CCR, FY 2024 Impact File |
| $C_{hd}$ | estimated cost per stay |
| $F$ | fixed-loss amount, \$42,750 |
| $\operatorname{med}_{-h}$ | median over the other hospitals' rows for the same DRG |
| $\operatorname{med}_{d' \neq d}$ | median over the same hospital's other DRGs |
| $L$ | $\log 1.5$, the flag rule's line |

**(1) Estimated cost** (CMS's outlier method, 68 FR 34495):
$$C_{hd} = c_{hd}\,\bigl(\rho^{\text{op}}_h + \rho^{\text{cap}}_h\bigr)$$

**(2) Test A: cost as unusual as payment, on the flag's side.**
$$g^{C}_{hd} = \log\frac{C_{hd}}{\operatorname{med}_{-h}\,C_{\cdot d}}, \qquad a^{C}_{hd} = g^{C}_{hd} - \operatorname{med}_{d' \neq d}\, g^{C}_{hd'}, \qquad \text{A} = (\text{high} \wedge a^{C} \ge L) \vee (\text{low} \wedge a^{C} \le -L)$$
The adjusted cost ratio is $A^{C}_{hd} = \exp(a^{C}_{hd})$; same pool as the rule, less rows with no estimated cost; a missing value counts as False.

**(3) Test B: average cost past the outlier line** (high flags only).
$$\text{B}_{hd} = \bigl(C_{hd} > T_{hd} + F\bigr), \qquad \text{outlier payment}_i = 0.8 \times \max\bigl(0,\; C_i - (\text{DRG payment}_i + F)\bigr)$$
The second formula is CMS's rule for one stay $i$ (68 FR 34506); on a row average, test B is strict [A].

**(4) Accounted for by cost:** $\text{A}_{hd} \vee (\text{high} \wedge \text{B}_{hd})$.

**(5) Outlier share as a ninth term.**
$$\bar y_h = \beta_0 + \sum_{k=1}^{7}\beta_k x_{hk} + \beta_8 \log\bigl(1 + \text{OUTFACT\_F}_h\bigr) + \varepsilon_h$$
$\bar y_h$ (mean log payment ratio) and the seven terms $x_{hk}$ are those of the expected level ([expected_level.md](expected_level.md)); blank `OUTFACT_F` counts as 0; the rule is re-run with this level, and a flag whose side changes is accounted for by the outlier share.

**(6) Other payers** (total payment only): $T_{hd} - M_{hd} > 5{,}000$ \$ [A] and the row is not flagged on the same side on Medicare payment.

**(7) One reason per flag:** the first test that holds, in the order cost → outlier share → other payers; otherwise "not accounted for".

**(8) Payment gap** (a payment to explain, never a saving):
$$g_{hd} = \log\frac{P_{hd}}{\operatorname{med}_{-h} P_{\cdot d}}, \qquad E_{hd} = \operatorname{med}_{-h} P_{\cdot d} \times \exp\bigl(\operatorname{med}_{d' \neq d}\, g_{hd'}\bigr), \qquad \text{gap}_{hd} = (P_{hd} - E_{hd})\, n_{hd}$$

**(9) How closely cost tracks payment:** $R^2 = \operatorname{corr}(a_{hd}, a^{C}_{hd})^2$ on rows; the same on hospital medians of $g$ and $g^{C}$; gain from extra columns as out-of-fold $R^2$, 10 folds grouped by hospital, seed 2024.

## Inputs

| Data | Used for |
|---|---|
| CMS (Centers for Medicare & Medicaid Services) Medicare Inpatient Hospitals by Provider and Service, 2024 | stays, covered charges, total and Medicare payment |
| FY 2024 IPPS Final Rule Impact File | operating and capital CCR (3,199 hospitals; medians 0.256 and 0.017) |
| FY 2024 Impact File variable descriptions, line 90 | the fixed-loss amount, \$42,750 |
| FY 2025 Impact File | `OUTFACT_F`; the seven terms of the expected level |
| FY 2024 and FY 2025 Impact Files | UCP per claim |
| 68 FR 34494 (Federal Register, 9 June 2003), [federalregister.gov](https://www.federalregister.gov/documents/2003/06/09/03-14492); saved copy [`sources/outlier_2003/`](sources/outlier_2003/README.md) | CMS's outlier method (not read by code) |

105 scored rows have no estimated cost because the hospital has no CCR.

## Results

| Result | Value | Source |
|---|---|---|
| High Medicare flags passing test A / test B / either ("charges also high") | 370 / 28 / **371** (81.4%) of 456 | nb13 c6 |
| High Medicare flags by first reason: cost / outlier share / not accounted for | **371 / 3 / 82** | nb13 c16 |
| Low Medicare flags by first reason | 108 / 6 / 258 | nb13 c16 |
| High total-payment flags: cost / outlier share / other payers / not accounted for | 471 / 3 / 516 / 34 | nb13 c16 |
| Medicare flags that drop with the ninth term | 13 of 828 | nb13 c27 |
| Payment gap: high / low Medicare flags | +\$220.5m / −\$212.6m | nb13 c13 |
| Payment gap: 82 high / 258 low not accounted for | \$18.8m / −\$44.9m | nb13 c19 |
| First cases for the outlier payment check (test B) | 28; gap \$56.6m | nb13 c30 |
| First cases also flagged in 2023, the year before ([also_flagged_2023.md](also_flagged_2023.md)) | 9 of 22 comparable, 40.9% (23.3%–61.3%), against 0.28% unflagged | nb13 c30 |
| $R^2$, adjusted payment on adjusted cost: all rows / high flags / hospital level | 0.140 / 0.532 / 0.323 | nb13 c23, c25 |
| Out-of-fold gain, patient fields + outlier share | +0.0018 | nb13 c27 |

All Medicare reasons, test counts and gaps are recomputed and asserted in the slide-building scripts (kept locally, not in this repo) (`medicare_flag_reasons`).

## Worked example (the slides' example hospital)

- Covered charges $c_{hd}$: \$111,641
- CCR: 0.155
- $C_{hd}$ = \$111,641 × 0.155 = \$17,304
- Test A: $A^{C}_{hd}$ = 1.78 ≥ 1.5 → passes
- Outlier line: \$17,508 + \$42,750 = \$60,258
- Test B: \$17,304 > \$60,258? → fails
- First reason: cost

## Limits

- **Row averages, not stays** [A]: test B misses rows where only some stays are outliers, so 28 is a floor, and it compares with total payment, which already holds any outlier payment. *Fix:* MedPAR (Medicare Provider Analysis and Review) claims with each stay's charges and outlier amount.
- **Approximate outlier line** [A]: fixed loss not wage-adjusted; the FY 2024 amount used for all of calendar 2024. *Fix:* the FY 2025 fixed-loss amount and each hospital's wage index on the claim.
- **One CCR per hospital**, from a March 2023 snapshot [A]. *Fix:* the Provider Specific File by effective date; HCRIS (Healthcare Cost Report Information System) cost reports.
- **Charges are set by the hospital**: "cost high too" cannot separate costlier cases from a charging or coding pattern [H]. *Fix:* medical records review.

## Reproduce

Functions: `flag_accounting.read_ccrs`, `estimated_cost`, `beyond_fixed_loss`, `same_side`, `first_reason`, `expected_payment`, `fit_strength`, `grouped_cv_r2`; `peer_check.compare_peers`; `payment_signal.run_signal`; `outlier_share.with_outlier_term`; `extremes_after.fit_expected_level`; `medicare_flag_reasons` in the slide-building scripts (kept locally, not in this repo). Impact Files go in `data/raw/impact_files/` (see the [README](../../README.md)).

```bash
uv run --locked jupyter execute --inplace notebooks/13_what_accounts_for_flags.ipynb
```
