# The CMS-expected level: a hospital-wide model of Medicare payment

## What it does

The Centers for Medicare & Medicaid Services (CMS) pays some hospitals more on purpose: for local wages, teaching, low-income patients, the cost of living in Alaska and Hawaii, rural status and uncompensated care. The CMS-expected level (the "predicted level" on the slides) fits each hospital's usual payment level on those published factors. The flag rule ([flag_rule.md](flag_rule.md)) uses it so that a row counts as extreme only after policy is allowed for; what the fit leaves unexplained is a lead for an expert, not evidence of a wrong payment.

Abbreviations: OLS ordinary least squares; UCP uncompensated care payments; FY federal fiscal year (1 October to 30 September); IPPS Inpatient Prospective Payment System; IME Indirect Medical Education; DSH Disproportionate Share Hospital; COLA cost-of-living adjustment; SCH Sole Community Hospital; MDH Medicare-Dependent Hospital; CAA Consolidated Appropriations Act; DRG Diagnosis Related Group (the type of stay); R² coefficient of determination. Labels: [E] evidence, [A] assumption, [H] hypothesis.

## The maths

| Symbol | Meaning |
|---|---|
| $h$, $d$ | a hospital; a type of stay (DRG) |
| $n_{hd}$ | discharges in row $(h,d)$ |
| $G_{hd}$ | average Medicare payment per stay as published (UCP included); total payment is handled the same way with `Avg_Tot_Pymt_Amt` |
| $u_h$ | UCP per claim, calendar 2024 (\$ per stay) |
| $P_{hd}$ | payment net of UCP |
| $W_{hd}$ | discharge-weighted mean of the *other* hospitals' $P$ for $d$ |
| $\bar x_h$ | the hospital's mean log payment ratio (the quantity modelled) |
| $D_h$ | number of scored types of stay at $h$ |
| $z_{hj}$ | the seven Impact File terms, $j = 1,\dots,7$ |
| $L_h$, $\tilde L_h$ | CMS-expected level; the same, centred on the middle hospital |
| $E_{hd}$ | predicted gross payment for a row |

Logs are natural logs; variances are population variances (divisor $N$) over rows.

**(1) UCP taken off.**
$$u_h = 0.75\,u_h^{\text{FY2024}} + 0.25\,u_h^{\text{FY2025}}, \qquad P_{hd} = G_{hd} - u_h$$
Calendar 2024 is nine months of FY 2024 and three of FY 2025; missing from a year's file means $u = 0$ that year; a row is dropped if either net payment is not above 0 (1 row).

**(2) Benchmark, ratio and hospital mean.**
$$W_{hd} = \frac{\sum_{h' \ne h} n_{h'd}\,P_{h'd}}{\sum_{h' \ne h} n_{h'd}}, \qquad x_{hd} = \log\frac{P_{hd}}{W_{hd}}, \qquad \bar x_h = \frac{1}{D_h}\sum_{d} x_{hd}$$
Pool: Maryland and the 21 changed codes out, $n_{hd} \ge 11$, at least 10 hospitals per type of stay; no extremes removed; hospitals with fewer than 10 rows dropped after the benchmarks are formed, leaving 2,160.

**(3) The fit.**
$$\bar x_h = \beta_0 + \sum_{j=1}^{7}\beta_j z_{hj} + \varepsilon_h, \qquad L_h = \hat\beta_0 + \sum_{j=1}^{7}\hat\beta_j z_{hj}$$
Unweighted OLS on 2,160 hospitals (`numpy.linalg.lstsq`), run separately for Medicare and total payment; $L_h$ is computed for every Impact File hospital.

| $j$ | Term (FY 2025 Impact File) | Coding |
|---|---|---|
| 1 | Wage index | $\log(\text{wage index})$ |
| 2 | Teaching (IME) | $\log(1 + \text{TCHOP})$, blank $= 0$ |
| 3 | Low-income patients (DSH) | $\log(1 + \text{DSHOPP})$, blank $= 0$ |
| 4 | Cost of living (Alaska, Hawaii) | $\log(\text{COLA})$ |
| 5 | SCH | 1 if provider type is 16 or 17, else 0 |
| 6 | MDH | 1 if the CAA 2024 MDH flag is `Y`, else 0 |
| 7 | Low-volume adjustment | $\log(\text{CAA 2024 adjustment})$, blank $= 1$ (so 0) |

UCP is the eighth term: a known dollar amount, taken off in (1) and added back in (5), not fitted.

**(4) Centred level (used by the flag rule).**
$$\tilde L_h = L_h - \operatorname{median}_{h' \in \text{pool}} L_{h'}$$
The seven pool hospitals with no Impact File row (14 rows) take $\tilde L_h = 0$ and no UCP.

**(5) Predicted gross payment.**
$$E_{hd} = W_{hd}\,e^{L_h} + u_h, \qquad e_{hd} = \log\frac{G_{hd}}{E_{hd}}$$

**(6) Share of between-hospital differences accounted for.** With $\bar y$ the overall mean and $\bar y_h$ the hospital mean of a row quantity $y$:
$$\text{Between}(y) = \tfrac{1}{N}\sum_{hd}(y_{hd} - \bar y)^2 - \tfrac{1}{N}\sum_{hd}(y_{hd} - \bar y_h)^2, \qquad S = \frac{\text{Between}(x^G) - \text{Between}(r)}{\text{Between}(x^G)}$$
$x^G_{hd} = \log(G_{hd}/W^G_{hd})$ is the gross log ratio; $r_{hd} = x^G_{hd} - L^G_h$ for the four-factor and seven-term stages (fitted on gross payments), $r_{hd} = e_{hd}$ for all eight terms.

**(7) Spread and dollars.** Spread of hospital levels $= \exp\big(Q_{0.9} - Q_{0.1}\big)$ of $\bar x^G_h$ before and of $\bar e_h$ after. Dollars per hospital: $\sum_d n_{hd}(G_{hd} - W^G_{hd})$ before, $\sum_d n_{hd}(G_{hd} - E_{hd})$ after; hospitals above and below are summed separately, as they cancel.

## Inputs

| Data | Used for |
|---|---|
| [Medicare Inpatient Hospitals – by Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service), 2024 | discharges, Medicare and total payment per hospital × DRG |
| [FY 2025 IPPS Impact File](https://www.cms.gov/files/zip/fy-2025-ipps-fr-impact-file.zip) | the seven terms; UCP per claim |
| [FY 2024 IPPS Final Rule Impact File](https://www.cms.gov/files/zip/fy2024-ipps-fr-impact-file.zip) | UCP per claim |
| [CMS MM13734](https://www.cms.gov/files/document/mm13734-inpatient-long-term-care-hospital-prospective-payment-system-fy-2025-changes.pdf) | the 21 DRG codes changed on 1 October 2024, left out |

The Impact File `Name` column is never read.

## Results

| Result | Value | Source |
|---|---|---|
| Hospital-level R², Medicare / total payment | **0.855** / 0.830 | notebook 08, cell 5 |
| Coefficients, Medicare: intercept; wage index; IME; DSH; cost of living; SCH; MDH; low volume | −0.216; 0.838; 0.948; 1.087; 1.073; 0.200; 0.140; 1.212 | `figure_numbers_v2.json` |
| Share of row-level spread that is between hospitals, Medicare | 81.1% | notebook 03, cell 41 |
| Between-hospital differences accounted for: four policy factors → + three rural rules → + UCP | **75.7% → 80.1% → 91.0%** (9.0% left) | `figure_numbers_v2.json` |
| Same, total payment, eight terms | 88.6% | notebook 03, cell 41 |
| Row-level spread accounted for, same three stages | 61.4% → 64.9% → 76.5% | notebook 08, cell 5 |
| Hospital levels, 90th ÷ 10th percentile, before → after: Medicare / total | **1.68 → 1.14** / 1.63 → 1.17 | `figure_numbers_v2.json` |
| Medicare payment above / below the other hospitals' level, before the factors | +\$6.14bn / −\$6.13bn (8.9% each of \$69.2bn) | notebook 03, cell 45 |
| Above / below the predicted level | **+\$1.67bn / −\$1.52bn** (2.4% / 2.2%) | notebook 03, cell 45 |
| Hospitals above; share of those dollars at the top tenth | 1,083; 59% | notebook 03, cell 45 |
| Check: out-of-sample R², Medicare | 85.3% (adjusted 85.4%) | notebook 09, cell 21 |
| Check: state added (49 terms) | +1.9 points out of sample; 5 of 828 flags drop, 5 added | notebook 09, cells 21 and 28 |
| Check: `OUTFACT_F` (CMS's outlier share) as a ninth term | R² 0.855 → 0.858; kept out, as it is built from the payments judged | notebook 08, cell 10 |

A coefficient near 1 on a log–log term means the factor passes through one for one; SCH and MDH hospitals are paid about $e^{0.200} \approx 1.22$ and $e^{0.140} \approx 1.15$ times what the other terms predict. The 9.0% is a share of log-ratio variance and the \$1.67bn a sum of dollars: neither converts into the other, and the dollars are payments to explain, not savings [H].

## Worked example (invented hospital, real coefficients)

Wage index 1.10, IME add-on 0.20, DSH add-on 0.12, no other terms:

- Intercept: −0.216
- Wage index: $0.838 \times \log 1.10 = +0.080$
- IME: $0.948 \times \log 1.20 = +0.173$
- DSH: $1.087 \times \log 1.12 = +0.123$
- $L_h = 0.160$ (1.17 × the weighted benchmark)
- Centre (middle hospital): −0.084
- $\tilde L_h = 0.160 - (-0.084) = 0.244$ (1.28 × the middle hospital)

The flag rule's real example hospital has a centred level of about 1.17 × the middle hospital; its flagged row is still 11.2 scaled MADs (median absolute deviations) out after that level.

## Limits

- **A fit, not CMS's formula, on planned values** [A]: FY 2025 factors stand for those paid on calendar 2024 claims. *Fix:* the Provider Specific File by effective date.
- **UCP is CMS's per-claim estimate** [A]; the 0.75/0.25 blend and "missing means none" are assumptions. *Fix:* each hospital's UCP by claim date.
- **Not in the level:** outlier payments, new-technology add-ons, quality-programme adjustments, transfers, severity within a DRG; the 9.0% left may be these or practice patterns [H]. *Fix:* MedPAR (Medicare Provider Analysis and Review) claims and HCRIS (Healthcare Cost Report Information System) cost reports.
- **Hospital-wide and one year:** one level per hospital; 0.855 in sample, 0.853 out of sample, untested on another year. *Fix:* the same fit on another year's file.

## Reproduce

Functions: `cms_factors.calendar_2024_ucp`, `net_of_ucp`, `read_ucp_per_claim`; `peer_check.analysis_pool`, `compare_peers(..., "weighted")`; `extremes_after.read_policy_factors`, `fit_expected_level`, `centred_levels`; `payment_signal.cms_expected_level` (what the flag rule calls); `between_by_stage`, `hospital_levels` in the slide-building scripts (kept locally, not in this repo). Code: [extremes_after.py](../../src/hospital_analysis/extremes_after.py), [cms_factors.py](../../src/hospital_analysis/cms_factors.py), [peer_check.py](../../src/hospital_analysis/peer_check.py), [payment_signal.py](../../src/hospital_analysis/payment_signal.py). With the CMS downloads in `data/raw/` (see the [README](../../README.md)):

```bash
uv run --locked jupyter execute --inplace notebooks/08_extremes_after.ipynb
```
