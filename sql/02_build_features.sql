CREATE OR REPLACE TABLE weekly_channel_spend AS
SELECT
    DATE_TRUNC('week', spend_date) AS week_start,
    COALESCE(SUM(CASE WHEN channel = 'tv' THEN spend END), 0.0) AS tv_spend,
    COALESCE(SUM(CASE WHEN channel = 'search' THEN spend END), 0.0) AS search_spend,
    COALESCE(SUM(CASE WHEN channel = 'social' THEN spend END), 0.0) AS social_spend,
    COALESCE(SUM(CASE WHEN channel = 'display' THEN spend END), 0.0) AS display_spend,
    SUM(spend) AS total_media_spend
FROM raw_media_spend
GROUP BY 1;

CREATE OR REPLACE TABLE mmm_modeling_mart AS
SELECT
    s.week_start,
    ROW_NUMBER() OVER (ORDER BY s.week_start) - 1 AS time_idx,
    EXTRACT(YEAR FROM s.week_start) AS year_num,
    EXTRACT(WEEK FROM s.week_start) AS week_of_year,
    s.sales,
    w.tv_spend,
    w.search_spend,
    w.social_spend,
    w.display_spend,
    w.total_media_spend,
    p.promo_flag,
    p.price_index,
    p.price_index - AVG(p.price_index) OVER () AS price_index_centered
FROM raw_sales_kpi AS s
INNER JOIN weekly_channel_spend AS w
    ON s.week_start = w.week_start
INNER JOIN raw_promotions_price AS p
    ON s.week_start = p.week_start
ORDER BY s.week_start;
