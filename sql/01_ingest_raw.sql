CREATE OR REPLACE TABLE raw_media_spend AS
SELECT
    CAST(spend_date AS DATE) AS spend_date,
    LOWER(TRIM(channel)) AS channel,
    CAST(spend AS DOUBLE) AS spend
FROM read_csv_auto('{raw_dir}/raw_media_spend.csv', header = TRUE);

CREATE OR REPLACE TABLE raw_promotions_price AS
SELECT
    CAST(week_start AS DATE) AS week_start,
    CAST(promo_flag AS INTEGER) AS promo_flag,
    CAST(price_index AS DOUBLE) AS price_index
FROM read_csv_auto('{raw_dir}/raw_promotions_price.csv', header = TRUE);

CREATE OR REPLACE TABLE raw_sales_kpi AS
SELECT
    CAST(week_start AS DATE) AS week_start,
    CAST(sales AS DOUBLE) AS sales
FROM read_csv_auto('{raw_dir}/raw_sales_kpi.csv', header = TRUE);
