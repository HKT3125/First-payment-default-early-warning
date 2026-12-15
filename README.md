# First Payment Default (FPD) Early-Warning Risk Analytics

An end-to-end **Credit Risk Analytics & Predictive Modeling** project on **1,196,066 disbursed retail installment contracts** (anonymized consumer finance dataset) built with **DuckDB SQL** and **Python (`scikit-learn`, `statsmodels`, `pandas`, `matplotlib`)**. The study establishes a zero-leakage origination-stage modeling pipeline, quantifies structural risk drivers via Maximum Likelihood Logistic Regression, validates Out-of-Time (OOT) decile lift on `2025Q1`, and translates predictive rankings into a scenario-based **ROI cost-benefit model** for pre-delinquency outreach.

---

## 1. Business Problem & Decision Framing

**First Payment Default (FPD)**—defaulting on the very first contractual installment due 30–45 days after disbursement—signals severe origination-stage affordability strain or early fraud, causing lenders to absorb full unamortized Customer Acquisition Cost (CAC) without recovering a single payment cycle.

* **Population:** Disbursed retail installment contracts signed between `2024-01-01` and `2025-04-20` (`N = 1,196,066`).
* **Target (`bad_first_due`):** Binary indicator (`1` if borrower defaulted on installment 1; baseline OOT FPD rate = `0.764%`).
* **Validation Split:** Strict Out-of-Time (OOT) split — **Train 2024** (`717,908` loans, FPD `0.707%`) vs. **Test 2025Q1** (`478,158` loans, FPD `0.764%`).
* **Operational Decision:** Evaluate whether Risk & Collections teams should deploy an automated outbound **"Welcome & Early Due Verification"** call workflow targeting the highest-risk decile (`Decile 1`: `47,816` loans/quarter).

---

## 2. Forensic Data Audit & Zero-Leakage Governance

Raw warehouse tables (`CONTRACT`: `6,234,093` rows; `CUSTOMER`: `1,000,528` rows) contained two critical integrity traps resolved in DuckDB (`sql/01_deduplication_and_maturity_guard.sql`):

1. **Phantom System Duplicate Drafts (~1.95M rows):** `CONTRACT` held `6.23M` rows for only `4,280,377` unique `SKP_CREDIT_CASE` IDs due to paired placeholder quotation rows (`XNA`, income = `0`). A priority-ranked `ROW_NUMBER()` deduplication pipeline preserved verified records and enforced a strict **1-row-per-contract** grain (`0` orphan customer keys).
2. **Right-Censoring / Immature Contracts Trap (57,418 rows purged):** Snapshot extraction occurred on `2025-06-04`. Because first installments fall due 30–45 days post-signing, contracts signed in May–June 2025 artificially displayed `0.000%–0.003%` FPD rates simply because their first payment had not yet come due. Applying a conservative **45-day Maturity Guard** purged all contracts signed after `2025-04-20`.
3. **Zero Post-Origination Leakage:** All downstream repayment variables (`SECOND_DUE`–`FOURTH_DUE`), post-disbursement billing (`AMT_BILLING`), and 2025 app logs were permanently excluded; customer age was recomputed strictly at signing date (`contract_date - birth_date`).

---

## 3. Exploratory Risk Patterns (Train Vintage 2024, `N = 717,908`)

* **Product Structure:** Unsecured digital **BNPL** recorded the highest FPD rate (**1.464%**, `2.07x` portfolio baseline), followed by **Two-Wheelers** (**1.253%**), whereas pre-screened **Cash Loans** recorded the lowest (**0.278%**).
* **Debt Burden Ratio (DBR = Annuity / Income):** Among verified-income borrowers, FPD scaled monotonically from **0.529%** (`DBR < 15%`) to **1.125%** (`DBR 45–60%`), while missing/zero-income contracts showed **1.236%** (`2.34x` vs. prime).
* **Lifecycle Age Pattern:** Borrowers aged **18–24** exhibited **1.418%** FPD (`2.69x` higher than the `25–34` prime cohort at `0.527%`).

| Product Line FPD | DBR Tier FPD | Age Bracket FPD |
| :---: | :---: | :---: |
| ![FPD by Product](figures/fig01_fpd_by_product.png) | ![FPD by DBR](figures/fig02_fpd_by_dbr.png) | ![FPD by Age](figures/fig03_fpd_by_age.png) |

---

## 4. Statistical Inference & Out-of-Time Predictive Results

### Key Structural Risk Drivers (Unpenalized MLE Logistic Regression, `N = 100,000` sample)
* **Debt Burden Ratio (DBR):** Higher DBR strongly increases FPD odds (**Odds Ratio = 12.09** per unit increase, `p = 0.0028`).
* **Down Payment Ratio (Skin-in-the-Game):** Higher upfront equity reduces FPD odds (**OR = 0.397**; every **+10 percentage points** in down payment is associated with an **~8.8% reduction** in FPD odds, `p = 0.012`).
* **Loan Tenor (`payment_num`):** Longer amortization schedules correlate with higher early default risk (**+3.7%** odds per additional month, `p = 0.003`).

### Out-of-Time Benchmark Comparison (`TEST 2025Q1`, `N = 478,158` loans)

| Model | OOT ROC-AUC | OOT PR-AUC | Capture Top 10% | Capture Top 30% |
| :--- | :---: | :---: | :---: | :---: |
| Majority-Class Benchmark (predict 0) | 0.500 | 0.0076 | — | — |
| Single-Rule Heuristic (`DBR > 35%` or `CL`) | 0.480 | 0.0074 | — | — |
| Shallow Decision Tree (`max_depth = 3`) | 0.598 | 0.0147 | — | — |
| **Predictive Logistic Regression (15 features)** | **0.642** | **0.0145** | **20.71%** | **50.40%** |

* **Risk Concentration (Decile Lift):** Decile 1 (`47,816` loans) concentrates **757 bad loans** at an observed FPD rate of **1.583%** — a **2.07x Lift** over the `0.764%` portfolio baseline. The top 3 deciles capture **50.40%** (`1,842 / 3,655`) of all portfolio defaults.

![ROC and PR Curves](figures/fig04_roc_pr_curve.png)
![Out-of-Time Decile Lift](figures/fig05_decile_lift.png)

---

## 5. Business Translation & Scenario ROI Analysis

Targeting an automated outbound **"Welcome & Early Due Verification"** call workflow to **Decile 1** (`47,816` accounts/quarter) at an assumed unit cost of **5,000 VND/call** (`239.1M VND` total cost) and an assumed `2.1M VND` average first installment (`results/tab07_roi_sensitivity.csv`):

| Scenario (Cure Rate) | Cured Accounts | Preserved Cash Flow | Operational Cost | Net Benefit | Estimated ROI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pessimistic (`10.0%`) | 75.7 | 159.0M VND | 239.1M VND | -80.1M VND | `-33.5%` |
| **Break-Even (`15.0%`)** | **113.8** | **239.1M VND** | **239.1M VND** | **0.0M VND** | **`0.0%`** |
| Moderate (`20.0%`) | 151.4 | 317.9M VND | 239.1M VND | +78.9M VND | `+33.0%` |
| **Target Illustrative (`30.0%`)** | **227.1** | **476.9M VND** | **239.1M VND** | **+237.8M VND** | **`+99.5%`** |
| Optimistic (`40.0%`) | 302.8 | 635.9M VND | 239.1M VND | +396.8M VND | `+166.0%` |

*(Note: Observed average annuity in Decile 1 is actually `2.99M VND`, making the `2.1M VND` assumption conservative. A randomized pilot with a control group is required to validate the empirical cure rate against the **15.0%** break-even threshold.)*

![ROI Sensitivity Curve](figures/fig06_roi_sensitivity.png)

---

## 6. Repository Structure

```text
first-payment-default-early-warning/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── fpd_risk_pipeline.py                # Reproducible DuckDB + Python E2E pipeline
├── sql/
│   └── 01_deduplication_and_maturity_guard.sql  # Standalone DuckDB ETL & Maturity Guard SQL
├── results/                                # Aggregated summary outputs only (zero PII)
│   ├── tab01_fpd_by_product.csv
│   ├── tab02_fpd_by_dbr.csv
│   ├── tab03_fpd_by_age.csv
│   ├── tab04_logistic_coefficients.csv
│   ├── tab05_model_comparison.csv
│   ├── tab06_decile_lift.csv
│   ├── tab07_roi_sensitivity.csv
│   ├── business_translation.json
│   └── tree_rules.txt
└── figures/
    ├── fig01_fpd_by_product.png
    ├── fig02_fpd_by_dbr.png
    ├── fig03_fpd_by_age.png
    ├── fig04_roc_pr_curve.png
    ├── fig05_decile_lift.png
    └── fig06_roi_sensitivity.png
```

### Data Confidentiality & Reproducibility
Raw loan-level CSV/Parquet files are confidential and excluded via `.gitignore`. Only aggregated group-level summary tables (`results/`) and visual outputs (`figures/`) are committed. To re-run end-to-end on local raw CSVs placed in `data/raw/`:

```bash
pip install -r requirements.txt
python src/fpd_risk_pipeline.py --rebuild-silver
```

### Key Limitations
* **Selection Bias:** Scope covers approved and disbursed contracts only (rejected applications are unobserved).
* **Self-Reported Income Noise:** Declared income is subject to measurement noise, and missing income exhibits quasi-complete separation in multivariable MLE logit (its descriptive risk is primarily absorbed via product indicators).
* **Associative Scope:** Regression coefficients reflect origination-stage statistical associations, not causal treatment effects.
