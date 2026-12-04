# Medicare hospital data case study

An analysis of public 2024 Medicare hospital data from the Centers for Medicare & Medicaid Services (CMS). It looks for patterns that may warrant further affordability or payment-integrity investigation.

## Question

> For the same type of hospital stay (DRG [Diagnosis Related Group]), are some hospitals paid by Medicare unusually more or less than others, hospital-wide or for specific types of stay within a hospital once its own usual level is allowed for?

Medicare pays hospitals differently on purpose (local wages, teaching, low-income patients), so a high payment alone is not a warning sign. The useful signal is a payment far from what the hospital's own level and the published payment rules lead us to expect. The findings help decide which specific types of stay within a hospital a payment-integrity expert should look at first.

## Findings

Eight published payment terms account for **91.0%** of the variance between hospitals. The rest in dollars: **$1.67bn** paid above the predicted level (2.4% of $69.2bn; $1.52bn below): affordability. Of **456 high flags** (payment integrity), **371** also have high estimated cost (outlier payment check; **28** past the outlier line, $56.6m), 3 follow the hospital's outlier share, **82** are not accounted for (claims and records check, $18.8m). 372 low flags mostly reflect peer mix and are not leads. Flags are leads for an expert, not proof.

- Slides: [`findings/slides.pptx`](findings/slides.pptx)
- One-page technical note: [`findings/technical_note.pdf`](findings/technical_note.pdf) (also as [Markdown](findings/technical_note.md))
- The maths behind each model, with sources: [`findings/technical/`](findings/technical/)

## Data

The data isn't included in this repo. The analysis uses nine public CMS datasets, all saved under `data/raw/`:

| # | Dataset | Year | Used by notebooks | Saved as |
|---|---|---|---|---|
| 1 | [Medicare Inpatient Hospitals - by Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service) (the main file) | 2024 | 01, then all through the database | `Medicare Inpatient Hospitals - by Provider and Service/2024/MUP_INP_RY26_P03_V10_DY24_PrvSvc.CSV` |
| 2 | Same page, 2023 release | 2023 | 13, 15 | `Medicare Inpatient Hospitals - by Provider and Service/2023/MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV` |
| 3 | [Medicare Inpatient Hospitals - by Provider](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider) | 2024 | 01, 02, 06 | `Medicare Inpatient Hospitals - by Provider/2024/mup_inp_ry26_p04_v10_dy24_prv.csv` |
| 4 | [Medicare Inpatient Hospitals - by Geography and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-geography-and-service) | 2024 | 01, 02, 11 | `Medicare Inpatient Hospitals - by Geography and Service/2024/MUP_INP_RY26_P03_V10_DY24_Geo.CSV` |
| 5 | [Medicare Outpatient Hospitals - by Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals/medicare-outpatient-hospitals-by-provider-and-service) | 2024 | 01, 02 (profiled only) | `Medicare Outpatient Hospitals - by Provider and Service/2024/MUP_OUT_RY26_P04_V10_DY24_Prov_Svc.csv` |
| 6 | [IPPS Impact File, FY 2024 final rule](https://www.cms.gov/files/zip/fy2024-ipps-fr-impact-file.zip) | FY 2024 | 03, 06–15 | `impact_files/fy2024/FY 2024 IPPS Final Rule Impact File.txt` |
| 7 | [IPPS Impact File, FY 2025](https://www.cms.gov/files/zip/fy-2025-ipps-fr-impact-file.zip) (interim final action) | FY 2025 | 03, 06–15 | `impact_files/fy2025/FY 2025 IPPS Impact File - Interim Final Action with Comment.txt` |
| 8 | [IPPS Impact File, FY 2023](https://www.cms.gov/files/zip/fy2023-ipps-fr-impact-file.zip) (correcting amendment) | FY 2023 | 13, 15 | `impact_files/fy2023/FY 2023 IPPS Correcting Amendment Impact File.txt` |
| 9 | [IPPS final rule Table 5, FY 2024](https://www.cms.gov/files/zip/fy2024-ipps-fr-table-5.zip) (DRG list with transfer and special-pay flags) | FY 2024 | 14 | `table5_fy2024/CMS-1785-F Table 5.txt` |

IPPS is the Inpatient Prospective Payment System; FY is the federal fiscal year (1 October to 30 September). The brief provides datasets 1 and 5; the others are public CMS files added to explain payment levels (6–8), check the flags against the year before (2, 8) and identify DRGs with transfer rules (9).

**CMS data pages (1–5):** choose the year on each page, download the zip, save it in `data/raw/` and extract it there, keeping its folder structure. Keep the PDF [Portable Document Format] data dictionaries and methodology documents where they are, because `01_view_data.ipynb` links to them. Notebook 11 also checks its quotes against three of these documents: the main inpatient zip's technical specification (`MUP_INP_RY23_20230425_TechSpec_508.pdf`) and data dictionary (`MUP_INP_RY23_20230426_DD_PrvSrvc_508.pdf`), and the FY 2024 Impact File's variable descriptions (`impact_files/fy2024/FY 2024 IPPS Final Rule Impact File - Variable Descriptions.txt`). CMS may rename files in later releases, so check the paths above.

**Impact Files and Table 5 (6–9):**

```bash
cd data/raw
mkdir -p impact_files table5_fy2024
curl -sSL -o impact_files/fy2023-ipps-fr-impact-file.zip https://www.cms.gov/files/zip/fy2023-ipps-fr-impact-file.zip
curl -sSL -o impact_files/fy2024-ipps-fr-impact-file.zip https://www.cms.gov/files/zip/fy2024-ipps-fr-impact-file.zip
curl -sSL -o impact_files/fy-2025-ipps-fr-impact-file.zip https://www.cms.gov/files/zip/fy-2025-ipps-fr-impact-file.zip
curl -sSL -o table5_fy2024/fy2024-ipps-fr-table-5.zip https://www.cms.gov/files/zip/fy2024-ipps-fr-table-5.zip
unzip impact_files/fy2023-ipps-fr-impact-file.zip -d impact_files/fy2023
unzip impact_files/fy2024-ipps-fr-impact-file.zip -d impact_files/fy2024
unzip impact_files/fy-2025-ipps-fr-impact-file.zip -d impact_files/fy2025
unzip table5_fy2024/fy2024-ipps-fr-table-5.zip -d table5_fy2024
```

The files used were downloaded on 2 and 3 December 2026. CMS may replace them, so check the SHA-256 [Secure Hash Algorithm, 256-bit] hashes:

```text
00a787de9c7a61d08f23d66ec11a315ea7c77961f7c025d6bd86e42bb57dec69  impact_files/fy2023-ipps-fr-impact-file.zip
296bf8ca432ea76a5b39348781e2b0c57d8c5b9fa9faf0fa49d45a3558e4f8f0  impact_files/fy2024-ipps-fr-impact-file.zip
1b650a7f96eef45938e3adff3d6fcea7fb0f1d1805807ae04266e8ee47270694  impact_files/fy-2025-ipps-fr-impact-file.zip
090b0c9d3b4f2565cea62cb858b0c913e53131458adb11c0d5691238e3b3923c  table5_fy2024/fy2024-ipps-fr-table-5.zip
c8dd4caed5c0b6cbe17acca96b74285abd9f497a6bf9c233f0044ba5a7273b40  impact_files/fy2023/FY 2023 IPPS Correcting Amendment Impact File.txt
7a9c5a00a9619463c357f68dda288e29428aadf72bf80ce209aa1612b2eaa4bd  impact_files/fy2024/FY 2024 IPPS Final Rule Impact File.txt
4a60ec6ff370e374cf193df1b6a2880aea57500394b4ab8288ebbb7219616b81  impact_files/fy2025/FY 2025 IPPS Impact File - Interim Final Action with Comment.txt
2cccf3889344797e75cb6b6b85335080992ad157a46cd920feb52028d0ad5db7  table5_fy2024/CMS-1785-F Table 5.txt
```

These are aggregated Original Medicare fee-for-service files, not individual claims: the main inpatient file leaves out any hospital and DRG with 10 or fewer discharges. They can flag patterns to investigate, but can't show that billing was improper.

## How to run

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12 or later. The project uses Python 3.14, which uv downloads if you don't have it. From the project folder, on macOS or Linux, run:

```bash
uv sync --locked
```

This installs the exact package versions in `uv.lock` and the shared code in `src/`. Run the notebooks in number order, from `01` to `15`: open them in an editor that supports Jupyter, such as VS [Visual Studio] Code, with the `.venv` Python as the kernel, or run one from the terminal:

```bash
uv run --locked jupyter execute --inplace notebooks/<notebook>.ipynb
```

Notebook 01 must run first, because it builds the database (`data/processed/cms_2024.duckdb`) that every later notebook reads.

| Notebook | What it does | Time to run |
|---|---|---|
| `01_view_data.ipynb` | Builds the database from the four CSVs and shows the data and what each column means. | A few seconds |
| `02_profile_inpatient.ipynb` | Checks data quality in all four files, in depth for the inpatient files, and compares every value with the raw files. | A few seconds |
| `03_hospital_wide_explained.ipynb` | How much of the spread in payments lies between hospitals rather than within them. | About 10 seconds |
| `04_types_of_stay_per_hospital.ipynb` | Which rows are kept and why. | About 10 seconds |
| `05_peer_average_and_small_groups.ipynb` | Four benchmarks for the other hospitals' level, extreme rows and small groups. | About 70 seconds |
| `06_patient_characteristics.ipynb` | Whether patient mix explains payment levels. | About 10 seconds |
| `07_urban_rural.ipynb` | Urban and rural hospitals, including the rural payment rules. | About 70 seconds |
| `08_extremes_after.ipynb` | The CMS-expected level and the flag rule (rule B: a row is flagged only when the median and the without-extremes benchmarks agree). | About 25 seconds |
| `09_state.ipynb` | State differences before and after the CMS-expected level. | About 20 seconds |
| `10_race_ethnicity_geography.ipynb` | Race and ethnicity by area and state, as measurement only. | About 5 seconds |
| `11_uncompensated_care.ipynb` | Why uncompensated care payments are inside both payment columns (CMS's definitions, its payment instructions and a test on the data), and what making them the eighth term of the CMS-expected level changes. | About 10 seconds |
| `12_blind_test.ipynb` | The pre-registered blind test of the flags (`notebooks/blind_test_preregistration.md`). | About 4 minutes |
| `13_what_accounts_for_flags.ipynb` | Estimated cost, outlier payments and the 28 first cases for an outlier review. | Not timed |
| `14_transfer_drgs.ipynb` | Whether unexplained flags concentrate in DRGs with transfer rules. | Not timed |
| `15_recurrence_2023.ipynb` | Whether the 2024 flags were also flagged in 2023 (pre-registered). | Not timed |

## Checks

Run all the checks with one command:

```bash
uv run --locked poe check
```

It runs Ruff's lint and format checks, then the tests with coverage, and fails if `uv.lock` doesn't match `pyproject.toml`. To fix formatting and lint issues automatically, run `uv run --locked poe fix`.

## Project layout

- `notebooks/`: the analysis notebooks in run order, the blind test's pre-registration, and `column_guide.csv`, which explains each data column
- `src/hospital_analysis/`: shared code for the notebooks
- `tests/`: tests for the shared code
- `findings/`: the slides, the one-page technical note, and `technical/`, one document per model with its sources
- `AI_USE.md`: how AI was used in this project
- `CLAUDE.md`: the project rules the AI tools worked under
- `pyproject.toml`, `uv.lock`: Python version, packages, check settings and exact package versions
