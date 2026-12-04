# Technical note: unusual Medicare inpatient payments, 2024

**Question.** For the same type of hospital stay (DRG, Diagnosis Related Group), are some hospitals paid by Medicare unusually more or less than others, hospital-wide or for specific types of stay within a hospital once its own usual level is allowed for? Main signal: Medicare payment; total payment (all payers) is the contrast.

**Findings in brief.** Eight published payment terms account for **91.0%** of the variance between hospitals. The rest in dollars: **$1.67bn** paid above the predicted level (2.4% of $69.2bn; $1.52bn below): affordability. Of **456 high flags** (payment integrity), **371** also have high estimated cost (outlier payment check; **28** past the outlier line, $56.6m), 3 follow the hospital's outlier share, **82** are not accounted for (claims and records check, $18.8m). 372 low flags mostly reflect peer mix and are not leads. Flags are leads for an expert, not proof. Detail: slides 3–5.

### Data, selection and method

| Step | Detail |
|---|---|
| Data | CMS (Centers for Medicare & Medicaid Services) Inpatient by [Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service) 2024 (provided) and 2023; by [Provider](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider) 2024; IPPS (Inpatient Prospective Payment System) Impact Files [FY 2024](https://www.cms.gov/files/zip/fy2024-ipps-fr-impact-file.zip), [FY 2025](https://www.cms.gov/files/zip/fy-2025-ipps-fr-impact-file.zip) (FY: federal fiscal year; FY 2023 for 2023); [MM13734](https://www.cms.gov/files/document/mm13734-inpatient-long-term-care-hospital-prospective-payment-system-fy-2025-changes.pdf) code changes; Table 5; [68 FR 34494](https://www.federalregister.gov/documents/2003/06/09/03-14492) (FR: Federal Register; outlier method) |
| Selection | 145,879 rows → drop Maryland (own rates) and 16 codes (of 21) changed on 1 Oct 2024; DRGs with 10+ hospitals; hospitals with 10+ DRGs → **136,750 rows, 2,160 hospitals, 377 DRGs**; 136,749 scored net of UCP (uncompensated care payments) |
| Method | (1) Hospital-wide: fit each hospital's level on published factors. (2) Within a hospital: flag DRGs far from the hospital's usual level. (3) Test the flags: cost check, blind test, 2023 check |

### Models (full maths in each linked document)

| Model | How it works | Result |
|---|---|---|
| **Expected level** (OLS, ordinary least squares): what the published factors predict a hospital is paid. [Maths](technical/expected_level.md) | 1. Average each hospital's payment ratios (its payment ÷ other hospitals', on a log scale). 2. Fit that average on 7 published Impact File factors: local wages, teaching, low-income patients, cost of living, 3 rural rules. 3. Uncompensated care is the 8th term: taken off each payment first, added back after | R² (share of variance explained) 0.855, 2,160 hospitals. Share of the variance between hospitals: 4 factors 75.7%, + rural rules 80.1%, + uncompensated care 91.0% |
| **Flag rule**: a type of stay paid far from what the hospital usually gets. Fixed rule; no labels to train on. [Maths](technical/flag_rule.md) | 1. Payment ratio = payment ÷ other hospitals' typical payment. 2. Usual level = the hospital's median ratio on its other DRGs. 3. Adjusted ratio = payment ÷ (typical payment × usual level). 4. Flag if 1.5 or more (high) or two-thirds or less (low), on both benchmarks (the median, and the average without extremes) | 828 flags (456 high, 372 low) at 433 hospitals |
| **Cost check**: is the cost high too, and past Medicare's outlier line? [Maths](technical/cost_check.md) | 1. Estimated cost = charges × the hospital's cost-to-charge ratio (CMS, FY 2024). 2. Test A: the same rule on cost (adjusted cost ratio 1.5 or more). 3. Test B: cost above total payment per stay + $42,750 (FY 2024 fixed-loss amount) | Of 456 high flags: test A 370, test B 28, either 371 |
| **Blind test** (pre-registered): are the flags real or noise? [Maths](technical/blind_test.md) | 1. Train a logistic regression on facts the rule never uses (stays, peer mix, hospital context, DRG), split by hospital. 2. Compare with the same model on flags shuffled within each hospital, 200 times. 3. Score: ROC AUC (0.5 = coin toss) | 0.84 against 0.71 shuffled; p = 1/201 |
| **Also flagged in 2023**, the year before. [Maths](technical/also_flagged_2023.md) | Run the same rule on 2023 (FY 2024 factors); keep rows present in both years; recomputed independently | 53 of 339 comparable high flags (15.6%) against 0.28% unflagged; 28 first cases: 9 of 22 |

### Key assumptions

| Assumption | Why chosen | Where it impacts |
|---|---|---|
| FY 2025 factors stand for calendar 2024 | One set for the 7 factors (9 months of 2024 fall in FY 2024); UCP blends both years. In the 2023 check other factor years move rates ≤ 0.4 points | Expected level, flags |
| UCP is a flat amount per stay | CMS pays it per claim; as a multiplier it would distort cheap DRGs (without UCP: 760 flags, not 828) | Every ratio; mostly low flags |
| Flag lines 1.5× and 2/3×; extremes beyond 3 scaled MADs; 10+ hospitals per DRG, 10+ DRGs per hospital | Judgement calls: a large gap, a reviewable list, enough peers. Extremes cut at 2.5 or 4 gives 1,496 / 1,448 total-payment flags vs 1,477 | How many flags |
| The hospital's outlier share is left out of the expected level | Outlier payments are part of what we test; in the benchmark they would hide the cases. Added as a 9th term, only 13 of 828 flags drop | Expected level |
| Cost from row averages; $42,750 not wage-adjusted | Only averages are published; FY 2024 amount used for all of 2024 | Cost check; the 28 |

### Limitations and the data that would settle them

| Limit | Effect | Data |
|---|---|---|
| Averages, not claims | No outlier amounts, length of stay, ICU (intensive care unit) days; an average can hide outlier stays | MedPAR (Medicare Provider Analysis and Review) claims via ResDAC (Research Data Assistance Center) |
| Hospitals set their own charges | Can't separate costlier care from high charges | HCRIS (Healthcare Cost Report Information System) cost reports; records |
| Transfer rule: an early transfer is paid less, per day; Table 5 lists the DRGs, not the stays | Unexplained flags are rarer in transfer DRGs (rate ratio 0.63), but transfers can't be seen | Transfer status in MedPAR |
| Payments not in our 8 terms: new-technology add-ons, quality adjustments (readmissions, value-based purchasing) | May sit in the 9% not accounted for (hypothesis) | Provider Specific File; add-on lists |
| Original Medicare only; rows ≤ 10 stays hidden | 632 of 828 flags on 11–20 stays; 730 of 1,024 total-payment high flags not high on Medicare (other payers) | Medicare Advantage, commercial claims |

**Next.** Payment integrity: outlier payment check of the 28 (payment-integrity expert, medical coder), then a claims and records check on a sample of the 82; stop if few turn up anything. Affordability: rank hospitals above the predicted level; compare stay length and ICU use with peers (MedPAR, HCRIS).

**Implementation.** Python 3.14, uv (locked), DuckDB; `run_signal()` reproduces every flag; notebooks 01–15 print every number; `poe check` runs 733 tests. Race and ethnicity are never inputs to the rule.
