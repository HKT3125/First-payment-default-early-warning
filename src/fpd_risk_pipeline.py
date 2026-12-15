"""
FIRST PAYMENT DEFAULT (FPD) EARLY-WARNING ANALYTICS PIPELINE
==========================================================
Project: Identifying application-stage predictors of First Payment Default (FPD)

End-to-end DuckDB + Python pipeline reproducing descriptive tables, MLE inference,
out-of-time decile lift, scenario ROI tables, and figures.

Pipeline
--------
  0. RAW -> SILVER (DuckDB): audit raw tables, deduplicate SKP_CREDIT_CASE,
     join CUSTOMER, build the FPD target, apply the 45-day Maturity Guard
     (contracts signed after 2025-04-20 purged), assign TRAIN/TEST cohorts.
  1. Descriptive tables : FPD by product, DBR tier, age bracket (Tables 1-3)
  2. Inference model    : unpenalized MLE logit on N=100,000 train sample (Table 4)
  3. Predictive models  : regularized logit + depth-3 tree, benchmarks (Table 5)
  4. Out-of-time lift   : decile lift & cumulative capture on 2025Q1 (Table 6)
  5. Scenario ROI       : break-even & sensitivity of the Welcome-Call workflow
  6. Figures 1-6

Run (end to end, from the raw CSV files):
    python src/fpd_risk_pipeline.py --rebuild-silver

Run (reuse the already-built Silver parquet, faster):
    python src/fpd_risk_pipeline.py

Requirements: pandas, numpy, scikit-learn, statsmodels, matplotlib, pyarrow, duckdb
Input : data/raw/CONTRACT.csv and CUSTOMER.csv
Output: results/, figures/, and data/silver/fpd_silver_rebuilt.parquet

Note: results are re-computed, so decimals can differ slightly from the report
if the model settings (seed, regularization) differ from the original run.
"""

import argparse
import sys
from pathlib import Path
import json
import warnings

import duckdb
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")
# Windows consoles (cp1258/cp1252) crash on Vietnamese characters in paths
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data" / "raw"
SILVER_DIR = BASE / "data" / "silver"
SILVER = SILVER_DIR / "fpd_silver_analytic_dataset.parquet"
SILVER_REBUILT = SILVER_DIR / "fpd_silver_rebuilt.parquet"
OUT = BASE
TAB = OUT / "results"
FIG = OUT / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SNAPSHOT_DATE = "2025-06-04"   # raw extraction date
MATURITY_DAYS = 45             # first installment due 30-45 days after signing
MATURITY_CUTOFF = "2025-04-20" # = snapshot - 45 days

SEED = 42
INFERENCE_N = 100_000
CALL_COST_VND = 5_000          # assumed cost per outbound call
ANNUITY_BAR_VND = 2_100_000    # average installment used in the report
CURE_RATES = [0.05, 0.10, None, 0.20, 0.30, 0.40]  # None -> break-even

TARGET = "bad_first_due"
FEATURES = [
    "log_amt_credit", "log_income", "is_income_missing_or_zero",
    "debt_burden_ratio", "down_payment_ratio", "payment_num", "flag_ins",
    "customer_age", "prod_CL", "prod_TW", "prod_CC", "prod_BNPL", "prod_OTHER",
    "gender_male", "cnt_children",
]
# Table 4 in the report omits prod_OTHER (very rare)
INFERENCE_FEATURES = [f for f in FEATURES if f != "prod_OTHER"]


# --------------------------------------------------------------------------
# 0. LOAD & FEATURE ENGINEERING
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# 0. RAW -> SILVER (DuckDB)
# --------------------------------------------------------------------------
VALID_STATUS = "('Finished','Active','Written off','Paid off','Signed','Sold')"


def audit_raw(con, contract_csv: str):
    """Forensic checks reported in Section 3.2 of the report."""
    q = f"""
    SELECT COUNT(*) AS raw_rows,
           COUNT(DISTINCT SKP_CREDIT_CASE) AS unique_cases,
           SUM(CASE WHEN FIRST_DUE='0' THEN 1 ELSE 0 END) AS first_due_0,
           SUM(CASE WHEN FIRST_DUE='1' THEN 1 ELSE 0 END) AS first_due_1
    FROM read_csv('{contract_csv}', all_varchar=true)
    """
    a = con.sql(q).df().iloc[0]
    print(f"[audit] raw rows={int(a.raw_rows):,} | unique SKP_CREDIT_CASE={int(a.unique_cases):,} "
          f"| duplicates={int(a.raw_rows - a.unique_cases):,} "
          f"| FIRST_DUE 0/1 = {int(a.first_due_0):,}/{int(a.first_due_1):,}")


def build_silver_from_raw(out_path: Path) -> Path:
    """Rebuild the FPD Silver dataset from CONTRACT.csv and CUSTOMER.csv.

    Steps: dedup (priority ranking) -> join CUSTOMER -> clean types -> FPD target
    -> Maturity Guard (contract_date <= 2025-04-20) -> TRAIN/TEST cohorts.
    """
    contract_csv = (RAW_DIR / "CONTRACT.csv").as_posix()
    customer_csv = (RAW_DIR / "CUSTOMER.csv").as_posix()
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    audit_raw(con, contract_csv)

    sql = f"""
    COPY (
      WITH ranked AS (
        SELECT
          CAST(SKP_CREDIT_CASE AS BIGINT) AS skp_credit_case,
          CAST(SKP_CLIENT AS BIGINT)      AS skp_client,
          TRIM(NAME_CREDIT_STATUS)        AS name_credit_status,
          UPPER(TRIM(PRODUCT))            AS product,
          TRY_CAST(AMT_CREDIT AS DOUBLE)  AS amt_credit,
          TRY_CAST(PAYMENT_NUM AS DOUBLE) AS payment_num,
          COALESCE(TRY_CAST(INIT_PAY AS DOUBLE), 0) AS init_pay,
          TRY_CAST(ANNUITY AS DOUBLE)     AS annuity,
          TRY_CAST(FLAG_INS AS DOUBLE)    AS flag_ins,
          TRY_CAST(AMT_INCOME_MAIN AS DOUBLE) AS amt_income_main,
          TRY_CAST(CNT_CHILDREN AS DOUBLE)    AS cnt_children_contract,
          FIRST_DUE,
          COALESCE(NULLIF(SIGN_CONTRACT_TIME,''), NULLIF(APPROVE_CONTRACT_TIME,''),
                   APPLY_CONTRACT_TIME) AS effective_time_str,
          ROW_NUMBER() OVER (
            PARTITION BY SKP_CREDIT_CASE
            ORDER BY
              CASE WHEN TRIM(NAME_EDUCATION_TYPE) != 'XNA'
                    AND AMT_INCOME_MAIN NOT IN ('0.0','0') THEN 1 ELSE 2 END,
              CASE WHEN TRIM(NAME_EDUCATION_TYPE) != 'XNA' THEN 1 ELSE 2 END,
              CASE WHEN AMT_INCOME_MAIN NOT IN ('0.0','0') THEN 1 ELSE 2 END
          ) AS case_rank
        FROM read_csv('{contract_csv}', all_varchar=true)
        WHERE TRIM(NAME_CREDIT_STATUS) IN {VALID_STATUS}
          AND FIRST_DUE IN ('0','1')
      ),
      dedup AS (SELECT * EXCLUDE (case_rank) FROM ranked WHERE case_rank = 1),
      cust AS (
        SELECT CAST(SKP_CLIENT AS BIGINT) AS skp_client,
               CASE WHEN LOWER(TRIM(NAME_GENDER)) IN ('male','female')
                    THEN UPPER(LEFT(TRIM(NAME_GENDER),1)) || LOWER(SUBSTR(TRIM(NAME_GENDER),2)) ELSE 'UNKNOWN' END AS gender,
               TRY_CAST(DATE_BIRTH AS TIMESTAMP) AS birth_ts,
               TRY_CAST(CNT_CHILDREN AS DOUBLE) AS cnt_children_customer
        FROM read_csv('{customer_csv}', all_varchar=true)
      ),
      joined AS (
        SELECT d.*, c.gender, c.birth_ts,
               COALESCE(d.cnt_children_contract, c.cnt_children_customer) AS cnt_children,
               TRY_CAST(d.effective_time_str AS TIMESTAMP)::DATE AS contract_date
        FROM dedup d LEFT JOIN cust c USING (skp_client)
      )
      SELECT
        skp_credit_case, skp_client, effective_time_str, contract_date,
        CAST(YEAR(contract_date) AS VARCHAR) AS contract_year,
        STRFTIME(contract_date, '%Y-%m') AS contract_year_month,
        CASE WHEN YEAR(contract_date) = 2024 THEN 'TRAIN_2024'
             WHEN contract_date BETWEEN DATE '2025-01-01' AND DATE '{MATURITY_CUTOFF}' THEN 'TEST_2025Q1'
             WHEN YEAR(contract_date) BETWEEN 2020 AND 2023 THEN 'HISTORICAL_2020_2023'
             ELSE 'OTHER_OLD' END AS model_split_cohort,
        CAST(FIRST_DUE AS INTEGER) AS bad_first_due,
        name_credit_status, product, amt_credit, payment_num, init_pay, annuity, flag_ins,
        CASE WHEN amt_credit + init_pay > 0 THEN init_pay / (amt_credit + init_pay) END AS down_payment_ratio,
        amt_income_main,
        CASE WHEN amt_income_main IS NULL OR amt_income_main <= 0 THEN 1 ELSE 0 END AS is_income_zero_or_missing,
        CASE WHEN amt_income_main > 0 THEN annuity / amt_income_main END AS debt_burden_ratio,
        gender,
        DATE_DIFF('year', birth_ts::DATE, contract_date) AS customer_age,
        LEAST(GREATEST(cnt_children, 0), 15) AS cnt_children
      FROM joined
      -- Maturity Guard: drop contracts signed after snapshot - 45 days (right-censored)
      WHERE contract_date IS NOT NULL AND contract_date <= DATE '{MATURITY_CUTOFF}'
    ) TO '{out_path.as_posix()}' (FORMAT PARQUET)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(sql)

    # Audit the Maturity Guard (contracts purged) and the 2025 monthly FPD profile
    purged = con.sql(f"""
        SELECT COUNT(*) FROM (
          SELECT CAST(SKP_CREDIT_CASE AS BIGINT) k,
                 TRY_CAST(COALESCE(NULLIF(SIGN_CONTRACT_TIME,''), NULLIF(APPROVE_CONTRACT_TIME,''),
                          APPLY_CONTRACT_TIME) AS TIMESTAMP)::DATE d
          FROM read_csv('{contract_csv}', all_varchar=true)
          WHERE TRIM(NAME_CREDIT_STATUS) IN {VALID_STATUS} AND FIRST_DUE IN ('0','1')
          GROUP BY 1, 2) WHERE d > DATE '{MATURITY_CUTOFF}'
    """).fetchone()[0]
    print(f"[silver] Maturity Guard: ~{purged:,} contracts signed after {MATURITY_CUTOFF} purged "
          f"(report: 57,418; approximate because of the per-row dedup grain)")
    print(f"[silver] written -> {out_path}")
    return out_path


def load_silver(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    print(f"[load] Silver rows: {len(df):,} ({path.name})")
    print(df["model_split_cohort"].value_counts().to_string())
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d[TARGET] = d[TARGET].astype(int)

    income = pd.to_numeric(d["amt_income_main"], errors="coerce")
    annuity = pd.to_numeric(d["annuity"], errors="coerce")
    credit = pd.to_numeric(d["amt_credit"], errors="coerce")
    init_pay = pd.to_numeric(d["init_pay"], errors="coerce").fillna(0)

    # Missing / zero income flag. DBR is *undefined* (NaN) in descriptive tables
    d["is_income_missing_or_zero"] = (income.isna() | (income <= 0)).astype(int)
    d["dbr_raw"] = np.where(d["is_income_missing_or_zero"] == 0, annuity / income, np.nan)

    # Model features (imputation rules from Appendix A, Table A.2)
    d["log_amt_credit"] = np.log1p(credit.fillna(credit.median()) / 1e6)
    d["log_income"] = np.log1p(income.clip(lower=0).fillna(0) / 1e6)
    d["debt_burden_ratio"] = pd.Series(d["dbr_raw"]).fillna(0.20).clip(0, 2)  # undefined -> 0.20 in the model only
    d["down_payment_ratio"] = (init_pay / (credit.fillna(0) + init_pay)).replace([np.inf, -np.inf], 0).fillna(0).clip(0, 1)
    d["payment_num"] = pd.to_numeric(d["payment_num"], errors="coerce").fillna(12).clip(1, 60)
    d["flag_ins"] = pd.to_numeric(d["flag_ins"], errors="coerce").fillna(0)
    d["customer_age"] = pd.to_numeric(d["customer_age"], errors="coerce").fillna(32).clip(18, 70)

    prod = d["product"].astype(str).str.strip().str.upper()
    for p in ["CL", "TW", "CC", "BNPL"]:
        d[f"prod_{p}"] = (prod == p).astype(int)
    d["prod_OTHER"] = (~prod.isin(["CD", "CL", "TW", "CC", "BNPL"])).astype(int)
    d["product_clean"] = prod

    d["gender_male"] = (d["gender"].astype(str).str.strip().str.lower() == "male").astype(int)
    d["cnt_children"] = pd.to_numeric(d["cnt_children"], errors="coerce").fillna(0).clip(0, 5)
    return d


# --------------------------------------------------------------------------
# 1. DESCRIPTIVE TABLES
# --------------------------------------------------------------------------
def fpd_table(d: pd.DataFrame, group_col: str, order=None) -> pd.DataFrame:
    g = d.groupby(group_col, dropna=False)[TARGET].agg(total="count", fpd_count="sum")
    g["fpd_rate_pct"] = g["fpd_count"] / g["total"] * 100
    base = d[TARGET].mean() * 100
    g["relative_risk_vs_portfolio"] = g["fpd_rate_pct"] / base
    if order is not None:
        g = g.reindex(order)
    return g.reset_index()


def descriptive_tables(train: pd.DataFrame):
    t1 = fpd_table(train, "product_clean").sort_values("fpd_rate_pct", ascending=False)
    t1.to_csv(TAB / "tab01_fpd_by_product.csv", index=False)

    dbr = train["dbr_raw"]
    labels = ["Missing/Zero income", "<15%", "15-30%", "30-45%", "45-60%", ">60%"]
    train = train.copy()
    train["dbr_group"] = pd.cut(dbr, [-np.inf, 0.15, 0.30, 0.45, 0.60, np.inf],
                                labels=labels[1:], right=False).astype(object)
    train.loc[train["is_income_missing_or_zero"] == 1, "dbr_group"] = labels[0]
    t2 = fpd_table(train, "dbr_group", order=labels)
    prime = t2.loc[t2["dbr_group"] == "<15%", "fpd_rate_pct"].iloc[0]
    t2["relative_risk_vs_prime"] = t2["fpd_rate_pct"] / prime
    t2.to_csv(TAB / "tab02_fpd_by_dbr.csv", index=False)

    train["age_group"] = pd.cut(train["customer_age"], [17, 24, 34, 44, 54, 200],
                                labels=["18-24", "25-34", "35-44", "45-54", "55+"])
    t3 = fpd_table(train, "age_group")
    prime = t3.loc[t3["age_group"] == "25-34", "fpd_rate_pct"].iloc[0]
    t3["relative_risk_vs_prime"] = t3["fpd_rate_pct"] / prime
    t3.to_csv(TAB / "tab03_fpd_by_age.csv", index=False)
    return t1, t2, t3


# --------------------------------------------------------------------------
# 2. INFERENCE MODEL (unpenalized MLE)
# --------------------------------------------------------------------------
def inference_model(train: pd.DataFrame) -> pd.DataFrame:
    sample = train.sample(n=min(INFERENCE_N, len(train)), random_state=SEED)
    X = sm.add_constant(sample[INFERENCE_FEATURES].astype(float))
    y = sample[TARGET]
    try:
        res = sm.Logit(y, X).fit(disp=0, maxiter=200)
    except Exception:
        res = sm.Logit(y, X).fit(disp=0, maxiter=500, method="bfgs")

    ci = res.conf_int()
    out = pd.DataFrame({
        "variable": res.params.index,
        "coef": res.params.values,
        "std_err": res.bse.values,
        "z": res.tvalues.values,
        "p_value": res.pvalues.values,
        "odds_ratio": np.exp(res.params.values),
        "ci_low": np.exp(ci[0].values),
        "ci_high": np.exp(ci[1].values),
    })
    out.to_csv(TAB / "tab04_logistic_coefficients.csv", index=False)

    # Scaled odds ratios for Down Payment (the +10pp / +20pp interpretation)
    b = res.params["down_payment_ratio"]
    for delta in (0.10, 0.20):
        print(f"[inference] Down payment +{int(delta*100)}pp -> OR = {np.exp(b*delta):.4f} "
              f"({(1-np.exp(b*delta))*100:.1f}% lower FPD odds)")
    return out


# --------------------------------------------------------------------------
# 3-4. PREDICTIVE MODELS, BENCHMARKS, OOT DECILES
# --------------------------------------------------------------------------
def predictive_models(train: pd.DataFrame, test: pd.DataFrame):
    Xtr, ytr = train[FEATURES].astype(float), train[TARGET]
    Xte, yte = test[FEATURES].astype(float), test[TARGET]

    logit = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    logit.fit(Xtr, ytr)
    p_logit = logit.predict_proba(Xte)[:, 1]

    tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED)
    tree.fit(Xtr, ytr)
    p_tree = tree.predict_proba(Xte)[:, 1]
    (TAB / "tree_rules.txt").write_text(export_text(tree, feature_names=FEATURES), encoding="utf-8")

    # Benchmarks
    # Majority class: a constant score => ROC-AUC is exactly 0.5
    p_major = np.zeros(len(yte))
    rule_flag = ((test["dbr_raw"] > 0.35) | (test["prod_CL"] == 1)).astype(int).values

    def recall_top(score, frac):
        k = int(len(score) * frac)
        idx = np.argsort(-score)[:k]
        return yte.values[idx].sum() / yte.values.sum()

    def row(name, score, flag, extra=None):
        recall = (flag[yte.values == 1]).mean() if flag is not None else np.nan
        r = {
            "model": name,
            "test_roc_auc": roc_auc_score(yte, score),
            "test_pr_auc": average_precision_score(yte, score),
            "brier": brier_score_loss(yte, np.clip(score, 0, 1)),
            "recall_at_operating_point": recall,
        }
        if extra:
            r.update(extra)
        return r

    # NOTE: the Brier score of the balanced-weight logit is NOT a calibrated-probability
    # metric (class_weight='balanced' inflates predicted probabilities). Read it with care.
    table5 = pd.DataFrame([
        row("Majority-class benchmark", p_major, p_major),
        row("Single-rule heuristic", rule_flag.astype(float), rule_flag),
        row("Decision tree (depth=3)", p_tree, (p_tree >= 0.5).astype(int)),
        row("Predictive logistic regression", p_logit, None,
            {"capture_top10pct": recall_top(p_logit, 0.10), "capture_top30pct": recall_top(p_logit, 0.30)}),
    ])
    table5.to_csv(TAB / "tab05_model_comparison.csv", index=False)

    # Decile lift (decile 1 = highest predicted risk)
    t = test[[TARGET, "annuity"]].copy()
    t["pred_prob"] = p_logit
    t["decile"] = pd.qcut(t["pred_prob"].rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    base = t[TARGET].mean()
    dec = t.groupby("decile").agg(
        total_loans=(TARGET, "count"),
        bad_loans=(TARGET, "sum"),
        prob_min=("pred_prob", "min"),
        prob_max=("pred_prob", "max"),
        avg_annuity=("annuity", "mean"),
    )
    dec["fpd_rate_pct"] = dec["bad_loans"] / dec["total_loans"] * 100
    dec["lift"] = (dec["bad_loans"] / dec["total_loans"]) / base
    dec["cum_bad"] = dec["bad_loans"].cumsum()
    dec["cum_capture_pct"] = dec["cum_bad"] / dec["bad_loans"].sum() * 100
    dec = dec.reset_index()
    dec.to_csv(TAB / "tab06_decile_lift.csv", index=False)

    return table5, dec, p_logit, yte.values


# --------------------------------------------------------------------------
# 5. SCENARIO ROI
# --------------------------------------------------------------------------
def roi_table(dec: pd.DataFrame) -> pd.DataFrame:
    d1 = dec.iloc[0]
    n_loans, n_bad = int(d1["total_loans"]), int(d1["bad_loans"])
    cost = n_loans * CALL_COST_VND
    breakeven = cost / (n_bad * ANNUITY_BAR_VND)
    rows = []
    for cr in CURE_RATES:
        cr = breakeven if cr is None else cr
        preserved = n_bad * cr * ANNUITY_BAR_VND
        net = preserved - cost
        rows.append({
            "cure_rate_pct": cr * 100,
            "cured_accounts": n_bad * cr,
            "preserved_cash_flow_vnd": preserved,
            "call_cost_vnd": cost,
            "net_benefit_vnd": net,
            "roi_pct": net / cost * 100,
        })
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "tab07_roi_sensitivity.csv", index=False)
    (TAB / "business_translation.json").write_text(json.dumps({
        "decile1_accounts": n_loans, "decile1_bad_loans": n_bad,
        "total_call_cost_vnd": cost, "break_even_cure_rate": breakeven,
        "observed_decile1_avg_annuity_vnd": float(d1["avg_annuity"]),
    }, indent=2), encoding="utf-8")
    print(f"[roi] cost={cost:,.0f} VND | break-even cure rate={breakeven:.1%} "
          f"| observed decile-1 avg annuity={d1['avg_annuity']:,.0f} VND")
    return out


# --------------------------------------------------------------------------
# 6. FIGURES
# --------------------------------------------------------------------------
def bar(ax, labels, values, title, ylabel="FPD rate (%)", baseline=None):
    ax.bar(labels, values, color="#2f6fb3")
    if baseline is not None:
        ax.axhline(baseline, color="#c0392b", ls="--", label=f"Baseline {baseline:.3f}%")
        ax.legend()
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", rotation=30)


def make_figures(train, t1, t2, t3, dec, roi, p_logit, y_test):
    base = train[TARGET].mean() * 100

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar(ax, t1["product_clean"], t1["fpd_rate_pct"], "Fig 1. FPD rate by product (Train 2024)", baseline=base)
    fig.tight_layout(); fig.savefig(FIG / "fig01_fpd_by_product.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar(ax, t2["dbr_group"], t2["fpd_rate_pct"], "Fig 2. FPD rate by DBR tier (Train 2024)", baseline=base)
    fig.tight_layout(); fig.savefig(FIG / "fig02_fpd_by_dbr.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar(ax, t3["age_group"].astype(str), t3["fpd_rate_pct"], "Fig 3. FPD rate by age (Train 2024)", baseline=base)
    fig.tight_layout(); fig.savefig(FIG / "fig03_fpd_by_age.png", dpi=160); plt.close(fig)

    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr, tpr, _ = roc_curve(y_test, p_logit)
    prec, rec, _ = precision_recall_curve(y_test, p_logit)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, p_logit):.3f}")
    axs[0].plot([0, 1], [0, 1], "k--", label="Random")
    axs[0].set(title="ROC (OOT 2025Q1)", xlabel="FPR", ylabel="TPR"); axs[0].legend()
    axs[1].plot(rec, prec, label=f"PR-AUC={average_precision_score(y_test, p_logit):.4f}")
    axs[1].axhline(y_test.mean(), color="k", ls="--", label=f"Baseline={y_test.mean():.4f}")
    axs[1].set(title="Precision-Recall (OOT 2025Q1)", xlabel="Recall", ylabel="Precision"); axs[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "fig04_roc_pr_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(dec["decile"].astype(str), dec["lift"], color="#2f6fb3")
    ax.axhline(1, color="#c0392b", ls="--", label="Lift = 1")
    ax.set(title="Fig 5. Decile lift (OOT 2025Q1)", xlabel="Risk decile (1 = highest)", ylabel="Lift"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig05_decile_lift.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(roi["cure_rate_pct"], roi["roi_pct"], marker="o")
    ax.axhline(0, color="#c0392b", ls="--")
    ax.set(title="Fig 6. ROI sensitivity to cure rate (illustrative)", xlabel="Cure rate (%)", ylabel="ROI (%)")
    fig.tight_layout(); fig.savefig(FIG / "fig06_roi_sensitivity.png", dpi=160); plt.close(fig)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="First Payment Default (FPD) end-to-end risk analytics pipeline")
    ap.add_argument("--rebuild-silver", action="store_true",
                    help="rebuild the Silver dataset from the raw CSV files (slow, ~minutes)")
    args = ap.parse_args()

    # Stage 0: raw -> silver (or reuse an existing silver parquet)
    if args.rebuild_silver or not SILVER.exists():
        silver_path = build_silver_from_raw(SILVER_REBUILT)
    else:
        silver_path = SILVER
    df = build_features(load_silver(silver_path))
    train = df[df["model_split_cohort"] == "TRAIN_2024"].copy()
    test = df[df["model_split_cohort"] == "TEST_2025Q1"].copy()

    # Sanity checks against the report
    print(f"[check] Train: {len(train):,} loans, FPD={train[TARGET].mean():.3%}  (report: 717,908 / 0.707%)")
    print(f"[check] Test : {len(test):,} loans, FPD={test[TARGET].mean():.3%}  (report: 478,158 / 0.764%)")
    assert test["contract_date"].astype(str).max() <= "2025-04-20", "Maturity Guard violated"
    assert df["skp_credit_case"].is_unique, "Grain violated: duplicates remain"

    t1, t2, t3 = descriptive_tables(train)
    inference_model(train)
    table5, dec, p_logit, y_test = predictive_models(train, test)
    roi = roi_table(dec)
    make_figures(train, t1, t2, t3, dec, roi, p_logit, y_test)

    print("\n[Table 5] Out-of-time model comparison")
    print(table5.round(4).to_string(index=False))
    print("\n[Table 6] Decile lift")
    print(dec.round(3).to_string(index=False))
    print(f"\nDone. Outputs saved in: {OUT}")


if __name__ == "__main__":
    main()
