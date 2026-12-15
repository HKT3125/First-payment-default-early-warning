-- ============================================================================
-- 01_deduplication_and_maturity_guard.sql
-- Standalone DuckDB SQL ETL for Origination-Stage FPD Risk Analytics
-- Steps:
--   1. Priority-ranked deduplication on SKP_CREDIT_CASE (6.23M -> 4.28M unique)
--   2. Join CUSTOMER demographics & compute exact age at signing date
--   3. Apply 45-day Maturity Guard (contract_date <= '2025-04-20') to eliminate
--      right-censored contracts signed within 45 days of snapshot ('2025-06-04')
--   4. Assign Out-of-Time cohorts (TRAIN_2024 vs. TEST_2025Q1)
-- ============================================================================

COPY (
    WITH ranked AS (
        SELECT
            CAST(SKP_CREDIT_CASE AS BIGINT)           AS skp_credit_case,
            CAST(SKP_CLIENT AS BIGINT)                AS skp_client,
            TRIM(NAME_CREDIT_STATUS)                  AS name_credit_status,
            UPPER(TRIM(PRODUCT))                      AS product,
            TRY_CAST(AMT_CREDIT AS DOUBLE)            AS amt_credit,
            TRY_CAST(PAYMENT_NUM AS DOUBLE)           AS payment_num,
            COALESCE(TRY_CAST(INIT_PAY AS DOUBLE), 0) AS init_pay,
            TRY_CAST(ANNUITY AS DOUBLE)               AS annuity,
            TRY_CAST(FLAG_INS AS DOUBLE)              AS flag_ins,
            TRY_CAST(AMT_INCOME_MAIN AS DOUBLE)       AS amt_income_main,
            TRY_CAST(CNT_CHILDREN AS DOUBLE)          AS cnt_children_contract,
            FIRST_DUE,
            COALESCE(
                NULLIF(SIGN_CONTRACT_TIME, ''),
                NULLIF(APPROVE_CONTRACT_TIME, ''),
                APPLY_CONTRACT_TIME
            ) AS effective_time_str,
            ROW_NUMBER() OVER (
                PARTITION BY SKP_CREDIT_CASE
                ORDER BY
                    CASE WHEN TRIM(NAME_EDUCATION_TYPE) != 'XNA'
                          AND AMT_INCOME_MAIN NOT IN ('0.0', '0') THEN 1 ELSE 2 END,
                    CASE WHEN TRIM(NAME_EDUCATION_TYPE) != 'XNA' THEN 1 ELSE 2 END,
                    CASE WHEN AMT_INCOME_MAIN NOT IN ('0.0', '0') THEN 1 ELSE 2 END
            ) AS case_rank
        FROM read_csv('data/raw/CONTRACT.csv', all_varchar=true)
        WHERE TRIM(NAME_CREDIT_STATUS) IN ('Finished', 'Active', 'Written off', 'Paid off', 'Signed', 'Sold')
          AND FIRST_DUE IN ('0', '1')
    ),
    dedup AS (
        SELECT * EXCLUDE (case_rank)
        FROM ranked
        WHERE case_rank = 1
    ),
    cust AS (
        SELECT
            CAST(SKP_CLIENT AS BIGINT) AS skp_client,
            CASE
                WHEN LOWER(TRIM(NAME_GENDER)) IN ('male', 'female')
                THEN UPPER(LEFT(TRIM(NAME_GENDER), 1)) || LOWER(SUBSTR(TRIM(NAME_GENDER), 2))
                ELSE 'UNKNOWN'
            END AS gender,
            TRY_CAST(DATE_BIRTH AS TIMESTAMP)  AS birth_ts,
            TRY_CAST(CNT_CHILDREN AS DOUBLE)   AS cnt_children_customer
        FROM read_csv('data/raw/CUSTOMER.csv', all_varchar=true)
    ),
    joined AS (
        SELECT
            d.*,
            c.gender,
            c.birth_ts,
            COALESCE(d.cnt_children_contract, c.cnt_children_customer) AS cnt_children,
            TRY_CAST(d.effective_time_str AS TIMESTAMP)::DATE          AS contract_date
        FROM dedup d
        LEFT JOIN cust c USING (skp_client)
    )
    SELECT
        skp_credit_case,
        skp_client,
        effective_time_str,
        contract_date,
        CASE
            WHEN YEAR(contract_date) = 2024 THEN 'TRAIN_2024'
            WHEN contract_date BETWEEN DATE '2025-01-01' AND DATE '2025-04-20' THEN 'TEST_2025Q1'
            WHEN YEAR(contract_date) BETWEEN 2020 AND 2023 THEN 'HISTORICAL_2020_2023'
            ELSE 'OTHER_OLD'
        END AS model_split_cohort,
        CAST(FIRST_DUE AS INTEGER) AS bad_first_due,
        name_credit_status,
        product,
        amt_credit,
        payment_num,
        init_pay,
        annuity,
        flag_ins,
        CASE WHEN amt_credit + init_pay > 0 THEN init_pay / (amt_credit + init_pay) END AS down_payment_ratio,
        amt_income_main,
        CASE WHEN amt_income_main IS NULL OR amt_income_main <= 0 THEN 1 ELSE 0 END AS is_income_zero_or_missing,
        CASE WHEN amt_income_main > 0 THEN annuity / amt_income_main END AS debt_burden_ratio,
        gender,
        DATE_DIFF('year', birth_ts::DATE, contract_date) AS customer_age,
        LEAST(GREATEST(cnt_children, 0), 15)             AS cnt_children
    FROM joined
    -- 45-day Maturity Guard (Snapshot 2025-06-04 minus 45 days = 2025-04-20)
    WHERE contract_date IS NOT NULL
      AND contract_date <= DATE '2025-04-20'
) TO 'data/silver/fpd_silver_analytic_dataset.parquet' (FORMAT PARQUET);
