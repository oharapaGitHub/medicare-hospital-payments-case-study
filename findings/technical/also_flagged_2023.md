# Also flagged in 2023, the year before: do the 2024 flags recur?

## What it does

The same flag rule ([flag_rule.md](flag_rule.md)), with the same lines and minimums, is run on the calendar 2023 file. The check counts how many 2024 flags were also flagged in 2023, the year before, on the same side, against the rate for rows not flagged in 2024.

Findings: **53 of 339** comparable high Medicare flags recur (**15.6%**, against **0.28%** for unflagged rows): a lift of **56**, still **18.5** against unflagged rows at the same hospitals and **10.9** against each flag's own DRG (Diagnosis Related Group). Persistence rises with the gap and the number of stays. A recurring flag is a more stable reason for an expert to look, not a finding that a payment is wrong.

"nb15 c17" is cell 17, counted from 0, of `notebooks/15_recurrence_2023.ipynb`; "nb13" is `notebooks/13_what_accounts_for_flags.ipynb`. Labels: [E] evidence, [A] assumption, [H] hypothesis.

## The maths

| Symbol | Meaning |
|---|---|
| $i$ | a 2024 scored row (hospital × DRG), changed codes left out |
| $s^{24}_i$, $s^{23}_i$ | rule side in 2024 and 2023: high, low or normal; $s^{23}_i$ missing if not scored in 2023 |
| $\sigma$ | the side studied |
| $\mathcal{C}$ | comparable rows: $s^{23}_i$ not missing |
| $z$ | 1.959964, the normal quantile for a 95% interval |

**(1) Changed codes** [A]. A DRG is left out if it is in only one year's file, its description differs, or
$$\text{shift}_d = \frac{\sum_h n^{24}_{hd}}{\sum_h n^{23}_{hd}} > 1.5 \quad\text{or}\quad < \tfrac{1}{1.5}$$
These 145 codes and the 21 changed on 1 October 2024 give 154 codes left out.

**(2) Recurrence, base rate and lift.**
$$r = \frac{\#\{i \in \mathcal{C} : s^{24}_i = \sigma,\ s^{23}_i = \sigma\}}{\#\{i \in \mathcal{C} : s^{24}_i = \sigma\}}, \qquad b = \frac{\#\{i \in \mathcal{C} : s^{24}_i = \text{normal},\ s^{23}_i = \sigma\}}{\#\{i \in \mathcal{C} : s^{24}_i = \text{normal}\}}, \qquad \text{lift} = r/b$$
A 2023 flag on the opposite side counts as not recurring. The same-hospital variant computes $b$ only at hospitals with a comparable flag on side $\sigma$.

**(3) Wilson 95% interval**, with $\hat p = k/n$:
$$\frac{\hat p + z^2/(2n)}{1 + z^2/n} \pm \frac{z\sqrt{\hat p(1-\hat p)/n + z^2/(4n^2)}}{1 + z^2/n}$$

**(4) Hospital bootstrap of the lift.** 2,000 draws (seed 20261203), hospital weights $\mathbf{w} \sim \text{Multinomial}(H, \tfrac1H, \dots, \tfrac1H)$:
$$\text{lift}^{*} = \frac{\sum_h w_h k_h \,/\, \sum_h w_h n_h}{\sum_h w_h k_{0h} \,/\, \sum_h w_h n_{0h}}$$
Interval: 2.5th and 97.5th percentiles. Hospitals are resampled because flags concentrate in hospitals ([blind_test.md](blind_test.md)).

**(5) Lift standardised by DRG**, with $b_d$ the base rate among comparable unflagged rows of DRG $d$:
$$\text{lift}_{\text{std}} = \frac{k}{\sum_{i \in \mathcal{C},\ s^{24}_i = \sigma} b_{d(i)}}$$

## Inputs

| Data | Used for |
|---|---|
| CMS (Centers for Medicare & Medicaid Services) Medicare Inpatient Hospitals by Provider and Service, 2023 (`MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV`) | the 2023 run: 146,427 rows, 2,945 hospitals |
| The same file for 2024 | the 2024 flags |
| FY (federal fiscal year) 2024 IPPS (Inpatient Prospective Payment System) Final Rule Impact File; fallback FY 2023 Correcting Amendment | the seven policy terms for 2023 (9 hospitals have none and take the middle level) |
| FY 2023 and FY 2024 Impact Files | UCP (uncompensated care payment) per claim, $0.75 \times$ FY 2023 $+ 0.25 \times$ FY 2024 |
| [`sources/recurrence_2023_preregistration.md`](sources/recurrence_2023_preregistration.md) | question, definitions, readings and kill criteria, written before the 2023 run; SHA-256 `a5b8b9ac…`, unchanged |

Sample: 132,116 scored 2024 rows after changed codes. Comparable: 339 of 444 high (76%) and 217 of 359 low (60%) Medicare flags. Every count was re-computed independently from the saved files.

## Results (Medicare payment unless stated)

| Result | Value | Source |
|---|---|---|
| High flags: recur / comparable | **53 / 339 = 15.6%** (12.2%–19.9%) | nb15 c17 |
| Base rate, comparable unflagged rows | **0.28%** | nb15 c17 |
| Lift (hospital bootstrap) | 56 (43–72) | nb15 c34 |
| Lift, same hospitals / standardised by DRG | 18.5 / 10.9 | nb15 c20 |
| High flags by stays 11–20 / 21–50 / 51+ | 12.0% / 19.8% / 29.2% | nb15 c17 |
| Low flags: recur / comparable; lift standardised by DRG | 37 / 217 = 17.1%; 5.9 | nb15 c20, c34 |
| "Charges also high" / "not accounted for" | 16.2% (45 of 278) / 13.6% (8 of 59) | nb15 c17 |
| The 28 first cases for the outlier payment check ([cost_check.md](cost_check.md)) | 9 of 22 comparable = 40.9% (23.3%–61.3%) | nb13 c30 |
| Check: unflagged rows at 1.3–1.4 / 1.4–1.5 flagged in 2023 | 4.2% / 3.4% | nb15 c29 |
| Check: median adjusted ratio of high flags, 2024 → 2023 | 1.68 → 1.06 (regression to the mean) | nb15 c20 |
| Check: without the 10 hospitals with most recurrences | 10.6% (lift 43) | nb15 c32 |
| Check: alternative factors and changed-code rules | rates move by at most 0.4 points | nb15 c25, c27 |

## Worked example (high Medicare headline)

- $r = 53/339 = 15.6\%$; Wilson interval with $z = 1.96$: 12.2%–19.9%
- $b = 0.28\%$ → lift $15.6\% / 0.28\% \approx 56$ (56.2 unrounded)
- Same hospitals: $b = 0.84\%$ → lift 18.5
- Each flag's own DRG base rate → lift 10.9

## Limits

- **Changed codes found from the data** [A]; alternatives move rates by at most 0.4 points. *Fix:* CMS's official MS-DRG (Medicare Severity DRG) version 41 change list.
- **FY 2024 factors stand for calendar 2023** [A]. *Fix:* the Provider Specific File by effective date.
- **Rows under 11 stays are suppressed in 2023**, so many small flags cannot be compared. *Fix:* MedPAR (Medicare Provider Analysis and Review) claims.
- **Recurrence cannot separate a persistent billing pattern from persistently different cases**, and two years show no trend. *Fix:* MedPAR claims, medical records review, and the 2022 and 2025 files.

## Reproduce

Functions: `recurrence.read_rows`, `read_factors_before_caa`, `with_fallback`, `changed_codes`, `recurrence`, `wilson`, `bootstrap_lift`, `standardised_lift`; `payment_signal.run_signal`; `extremes_after.rule_b`, `compare_without`; `peer_check.compare_peers`. Needs the 2023 and 2024 files under `data/raw/Medicare Inpatient Hospitals - by Provider and Service/<year>/` and the FY 2023–2025 Impact Files under `data/raw/impact_files/`.

```bash
uv run --locked jupyter execute --inplace notebooks/15_recurrence_2023.ipynb
```
