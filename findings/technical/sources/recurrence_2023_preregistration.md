# Pre-registration: do the 2024 rule B flags recur in 2023?

Written on 3 December 2026 at about 18:55 (GMT), BEFORE the 2023 file has been run through rule B or joined to the 2024 flags. Its SHA-256 (Secure Hash Algorithm, 256-bit) hash is recorded in `preregistration.sha256` beside it. Any later change to the plan is written in the notebook as a deviation, with its reason; this file is not edited.

Terms: CMS (Centers for Medicare & Medicaid Services); DRG (Diagnosis Related Group, the type of stay); MS-DRG (Medicare Severity DRG); FY (federal fiscal year, 1 October to 30 September); IPPS (Inpatient Prospective Payment System); UCP (uncompensated care payments); CI (confidence interval). Labels: [E] evidence, [A] assumption, [H] hypothesis.

## Question

Of the 2024 rule B flags (one hospital × one DRG row), how many of the same rows also flag, on the same side, when the same rule runs on the calendar 2023 file? Medicare payment is the primary signal (828 flags: 456 high, 372 low); total payment (1,477 flags) is secondary.

## The 2024 flags (fixed)

Reproduced exactly as notebook 13 does: `load_rows.load_screen()`, `cms_factors.net_of_ucp()` with the calendar 2024 UCP blend, `extremes_after.read_policy_factors(IMPACT25)` and `payment_signal.run_signal()`. The run stops if the counts are not 828 (456 / 372) and 1,477 (1,024 / 453). Lead types for high Medicare flags come from notebook 13's code, unchanged: "charges also high" (adjusted estimated-cost ratio beyond the line on the same side, or cost beyond payment + fixed loss) and "not accounted for" (no reason in notebook 13's fixed order).

## The 2023 run

- Data: "Medicare Inpatient Hospitals - by Provider and Service", data year 2023, from data.cms.gov, read with the same columns as 2024 (no hospital names).
- UCP: 0.75 × FY 2023 + 0.25 × FY 2024 per-claim amounts (FY 2023 Correcting Amendment Impact File; FY 2024 Final Rule Impact File), the same convention as 2024.
- Policy factors: the 2024 run uses the Impact File of the FY that starts during the data year (FY 2025). The mirror for 2023 is the FY 2024 Impact File. It has no "CAA 2024" (Consolidated Appropriations Act) MDH (Medicare-Dependent Hospital) flag or low-volume column, so MDH is taken from provider type 14 or 15 and the low-volume adjustment from its "Low Volume Hospital Adjustment" column [A]. Hospitals missing from the FY 2024 file take their FY 2023 file values [A]. Sensitivity: the FY 2025 factors used for 2024.
- Changed codes left out of the 2023 run: the codes changed on 1 October 2023 (MS-DRG v41), the mirror of the 21 codes changed on 1 October 2024 left out of 2024. If an official list cannot be obtained in time, they are found from the data: codes present in only one of the 2023 and 2024 files, or whose description differs between them [A].
- Same rule, same thresholds (1.5 and two-thirds, k, minimums of 11 stays, 10 hospitals and 10 rows), run separately on Medicare and total payment.

## Join and definitions

- Join on hospital (CCN, CMS Certification Number, used only as a key and never printed) × DRG code. Rows whose DRG changed on 1 October 2023 or 1 October 2024 are left out of the join.
- **Comparable row:** a row scored by rule B in 2024 (in the median comparison) AND scored in 2023 for the same signal.
- **Recurs:** a 2024 flag whose comparable 2023 row fires on the SAME side, for the same signal. A 2023 flag on the opposite side counts as not recurring (and is reported).
- **Recurrence rate:** recurring flags ÷ comparable 2024 flags, by signal and side.
- **Base rate:** among comparable rows NOT flagged in 2024 (either side) on that signal, the share that fires on that side in 2023.
- **Lift:** recurrence rate ÷ base rate.
- **Coverage:** 2024 flags with no comparable 2023 row (hospital not in the file, fewer than 11 stays, code changed, or not scored), reported by reason where the data allows.

## Intervals

- Rates: Wilson 95% intervals.
- Lift: 95% percentile interval from a cluster bootstrap that resamples hospitals (2,000 draws, seed 20261203), because flags concentrate in hospitals (notebook 12).

## Cuts

By signal (Medicare primary, total secondary) × side; by stays band in 2024 (11–20, 21–50, 51+), with the base rate computed within the same band; and, for high Medicare flags, by lead type (charges also high; not accounted for).

## Hypotheses

- H1 [H]: high Medicare flags recur more than chance: lift > 1 with the bootstrap interval's lower end above 1.
- H2 [H]: low Medicare flags recur less than high ones (notebook 12: peer mix drives low flags).
- H3 [H]: recurrence rises with stays band (fewer stays, more noise).
- H4 [H, two-sided, exploratory]: "charges also high" flags and "not accounted for" flags recur at different rates.

## Secondary checks (named now, so they are not chosen after seeing the result)

- Hospital concentration: the base rate among comparable unflagged rows at the SAME hospitals that hold a 2024 flag on that signal and side; lift against that base rate.
- Regression to the mean: the 2023 adjusted ratio (median benchmark) of the 2024 flags, compared with their 2024 ratio.
- Sensitivity: FY 2025 factors for 2023; leaving out codes whose national discharges change by more than 1.5× in either direction between the two years.

## Reading the result

- "Recurs more than chance": H1 holds.
- Recurrence rate of the high Medicare flags: 33% or more reads as "largely persistent"; 10% to under 33% "partly persistent"; under 10% "mostly transient".
- Nothing here shows a payment is wrong: a recurring flag is a more stable reason for an expert to look, not a finding.

## Kill criteria

Stop and report if the 2024 counts do not reproduce, or if fewer than half of the 2024 Medicare flags have a comparable 2023 row.
