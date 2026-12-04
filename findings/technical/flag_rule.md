# The flag rule: types of stay paid far from a hospital's usual level

## What it does

For each specific type of stay within a hospital, the rule works out an expected payment: what other hospitals are typically paid for it, times the hospital's usual level. It flags the row **high** when Medicare paid at least 1.5 times that, and **low** at two-thirds or less. "Typically paid" is measured two ways and both must agree; a flag is a lead for an expert, never proof that a payment is wrong.

Abbreviations: CMS Centers for Medicare & Medicaid Services; DRG Diagnosis Related Group (the type of stay); MAD median absolute deviation; UCP uncompensated care payments; FY federal fiscal year; IPPS Inpatient Prospective Payment System; ROC AUC area under the receiver operating characteristic curve. Labels: [E] evidence, [A] assumption, [H] hypothesis.

## The maths

| Symbol | Meaning |
|---|---|
| $h$, $d$ | a hospital; a type of stay (DRG) |
| $n_{hd}$ | discharges in the row |
| $G_{hd}$ | average Medicare payment per stay as published (UCP included) |
| $u_h$ | UCP per claim, calendar 2024: $0.75\,u^{\text{FY2024}}_h + 0.25\,u^{\text{FY2025}}_h$ |
| $P_{hd}$ | payment net of UCP (the second signal uses total payment net of UCP) |
| $M_{hd}$, $V_{hd}$ | benchmark (iii), the median; benchmark (iv), the weighted mean without extremes; $B$ is either |
| $r_{hd}$, $U_{hd}$, $A_{hd}$ | payment ratio; usual level; adjusted ratio (one set per benchmark) |
| $\tilde L_h$ | the hospital's centred CMS-expected level ([expected_level.md](expected_level.md)) |
| $z_{hd}$, $k$ | robust distance in scaled MADs; extreme cut-off, 3 |

Logs are natural logs.

**(0) Pool.** $P_{hd} = G_{hd} - u_h$ (1 row dropped as not above $u_h$). Maryland and the 21 DRG codes changed on 1 October 2024 are out; a row needs $n_{hd} \ge 11$ and a type of stay at least 10 hospitals. After the benchmarks, hospitals with fewer than 10 rows are dropped from scoring but still count as comparison hospitals.

**(1) Benchmark (iii).**
$$M_{hd} = \operatorname{median}_{h' \ne h}\, P_{h'd}$$

**(2) Extremes, after the expected level.**
$$y_{hd} = \log P_{hd} - \tilde L_h, \quad m_d = \operatorname{median}_{h} y_{hd}, \quad \text{MAD}_d = \operatorname{median}_{h}\lvert y_{hd} - m_d \rvert, \quad z_{hd} = \frac{y_{hd} - m_d}{1.4826 \times \text{MAD}_d}$$
A row is extreme if $\lvert z_{hd} \rvert > k = 3$; a type of stay with $\text{MAD}_d = 0$ has none.

**(3) Benchmark (iv).** With $w_{hd} = n_{hd}$ if the row is not extreme, else 0:
$$V_{hd} = \frac{\sum_{h' \ne h} w_{h'd}\,P_{h'd}}{\sum_{h' \ne h} w_{h'd}}$$
Extreme rows are still scored; they just shape no one else's benchmark.

**(4) Ratio, usual level, adjusted ratio.**
$$\log r_{hd} = \log\frac{P_{hd}}{B_{hd}}, \qquad \log U_{hd} = \operatorname{median}_{d' \ne d}\,\log r_{hd'}, \qquad A_{hd} = \frac{P_{hd}}{B_{hd}\,U_{hd}}$$
$B_{hd}\,U_{hd}$ is the expected payment; the usual level leaves the row itself out.

**(5) Flag ("rule B").**
$$\text{high} \iff \log A^{(M)}_{hd} \ge \log 1.5 \ \text{ and } \ \log A^{(V)}_{hd} \ge \log 1.5, \qquad \text{low} \iff \log A^{(M)}_{hd} \le -\log 1.5 \ \text{ and } \ \log A^{(V)}_{hd} \le -\log 1.5$$

The rule has no fitted parameters apart from the expected level, fitted once per payment and held fixed in every re-run; it was never tuned to a label.

## Inputs

| Data | Used for |
|---|---|
| [Medicare Inpatient Hospitals – by Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service), 2024 | discharges; Medicare payment (main signal); total payment (second signal); charges only in the [cost check](cost_check.md) |
| [FY 2025 IPPS Impact File](https://www.cms.gov/files/zip/fy-2025-ipps-fr-impact-file.zip) | the seven terms of the expected level; UCP per claim |
| [FY 2024 IPPS Final Rule Impact File](https://www.cms.gov/files/zip/fy2024-ipps-fr-impact-file.zip) | UCP per claim; cost-to-charge ratios for the cost check |
| [CMS MM13734](https://www.cms.gov/files/document/mm13734-inpatient-long-term-care-hospital-prospective-payment-system-fy-2025-changes.pdf) | the 21 changed DRG codes, left out |

## Results

| Result | Value | Source |
|---|---|---|
| Scored rows | 136,749 at 2,160 hospitals, 377 types of stay | notebook 13, cell 2 |
| **Medicare flags** | **828 (456 high, 372 low) at 433 hospitals** | notebook 08, cell 12 |
| Total-payment flags | 1,477 (1,024 high, 453 low) at 614 hospitals | notebook 08, cell 12 |
| Medicare flags on rows with 11 to 20 stays | 632 of 828 | notebook 08, cell 61 |
| High Medicare flags with charges also high | 371 of 456 (81%) | notebook 13, cells 6 and 16 |
| High Medicare flags accounted for by neither charges nor outlier share | 82; payment gap \$18.8m (to explain, not a saving) | notebook 13, cell 19 |
| Check: cut-off $k$ = 2.5 / 3 / 4 | 833 / 828 / 818 flags | notebook 08, cell 64 |
| Check: seven-term level on gross payments | 760 flags; 578 the same, 182 dropped, 250 new | notebook 08, cell 21 |
| Check: benchmark adjusted for each peer's expected level | 795 flags; 663 of 828 unchanged | notebook 12, cell 29 |
| Check: blind test ([blind_test.md](blind_test.md)) | ROC AUC 0.843 against 0.709 shuffled within hospital | notebook 12, cell 17 |
| Check: also flagged in 2023, the year before ([also_flagged_2023.md](also_flagged_2023.md)) | 53 of 339 comparable high flags, 15.6%, against 0.28% unflagged | notebook 15, cell 17 |

## Worked example

**Made-up, seven hospitals, same expected level.** Payments \$9,000, \$10,000, \$11,000, \$12,000, \$13,000, \$40,000 (O6) and \$24,000 (H); stays 10, 20, 40, 20, 10, 15, 12.

- Median \$12,000; MAD of log distances 0.182; scaled MAD 1.4826 × 0.182 = 0.270
- O6: 1.204 ÷ 0.270 = 4.5 → extreme; H: 0.693 ÷ 0.270 = 2.6 → not extreme
- $M = (11{,}000 + 12{,}000)/2 = 11{,}500$; $V = (9{,}000 \times 10 + 10{,}000 \times 20 + 11{,}000 \times 40 + 12{,}000 \times 20 + 13{,}000 \times 10)/100 = 11{,}000$ (14,783 with O6 kept in)
- $U = 1.25$ (median of H's other ratios)
- $A^{(M)} = 24{,}000 / (11{,}500 \times 1.25) = 1.67$; $A^{(V)} = 24{,}000 / 13{,}750 = 1.75$ → **high**

**Real hospital (name hidden), Medicare net of UCP.**

- $P = \$13{,}148$; $B$ = \$4,426 (iii), \$4,829 (iv)
- $r$ = 2.97 (iii), 2.72 (iv); $U$ = 1.24 (iii), 1.13 (iv), over 160 types of stay
- Expected payment (iii): \$5,479
- $A$ = 2.97 ÷ 1.24 = **2.40**; 2.72 ÷ 1.13 = **2.40** → high
- Total payment: 2.05 and 2.08 → high on both signals (recomputed with `slide_charts.pick_example`, run by the slide-building scripts (kept locally, not in this repo))
- Robust distance 11.2 scaled MADs → extreme, so no weight in others' benchmark (iv)
- Adjusted cost ratio 1.78 ([cost_check.md](cost_check.md)) → charges high too

## Limits

- **Averages, not claims** [A]: a flag points to a pattern, never a wrong payment. *Fix:* MedPAR (Medicare Provider Analysis and Review) claims with length of stay, severity and the outlier amount paid.
- **Small rows are noisy:** 632 of 828 Medicare flags sit on rows with 11 to 20 stays. *Fix:* claims without CMS's suppression of small rows.
- **Low flags are weaker:** they follow which hospitals treat the type of stay and may reflect another payer paying first; they are not underpayment leads. *Fix:* claims with payer detail.
- **Charges cannot settle "cost high too"** [H]: hospitals set their own charges. *Fix:* medical records review and HCRIS (Healthcare Cost Report Information System) cost reports.

## Reproduce

Functions: `payment_signal.run_signal(rows, changed, factors, payment="medicare")` (`payment="pay"` for total payment; `k=`, `min_n=`, `min_hospitals=`, `min_rows=`, `level=`), `payment_signal.summary`; `peer_check.analysis_pool`, `peer_level`, `compare_peers`, `leave_one_out_median`, `flags`, `combine`; `extremes_after.compare_without`, `robust_distance_after`, `peer_level_without`, `rule_b`; `cms_factors.net_of_ucp`. Code: [payment_signal.py](../../src/hospital_analysis/payment_signal.py), [peer_check.py](../../src/hospital_analysis/peer_check.py), [extremes_after.py](../../src/hospital_analysis/extremes_after.py), [cms_factors.py](../../src/hospital_analysis/cms_factors.py). With the CMS downloads in `data/raw/` (see the [README](../../README.md)):

```bash
uv run --locked jupyter execute --inplace notebooks/08_extremes_after.ipynb
```
