PRAGMA application_id = 1397642322;
PRAGMA user_version = 2;

CREATE TABLE etl_metadata (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);

CREATE TABLE bronze_reviews (
    source_row_id INTEGER PRIMARY KEY CHECK (source_row_id > 0),
    product_name TEXT NOT NULL,
    review_body TEXT NOT NULL,
    review_rating INTEGER NOT NULL CHECK (review_rating BETWEEN 1 AND 5)
);

CREATE TABLE silver_reviews (
    review_id TEXT PRIMARY KEY NOT NULL,
    source_row_id INTEGER NOT NULL UNIQUE,
    product_name TEXT NOT NULL,
    review_body TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    review_rating INTEGER NOT NULL CHECK (review_rating BETWEEN 1 AND 5),
    sentiment_label TEXT NOT NULL CHECK (sentiment_label IN ('Olumsuz', 'Nötr', 'Olumlu')),
    raw_char_len INTEGER NOT NULL CHECK (raw_char_len >= 0),
    char_len INTEGER NOT NULL CHECK (char_len >= 0),
    text_group_id TEXT NOT NULL,
    has_rating_conflict INTEGER NOT NULL CHECK (has_rating_conflict IN (0, 1)),
    has_sentiment_conflict INTEGER NOT NULL CHECK (has_sentiment_conflict IN (0, 1)),
    is_empty_after_preprocessing INTEGER NOT NULL CHECK (is_empty_after_preprocessing IN (0, 1)),
    split TEXT CHECK (split IS NULL OR split IN ('train', 'validation', 'test')),
    FOREIGN KEY (source_row_id) REFERENCES bronze_reviews(source_row_id)
);

CREATE INDEX idx_silver_sentiment ON silver_reviews(sentiment_label);
CREATE INDEX idx_silver_rating ON silver_reviews(review_rating);
CREATE INDEX idx_silver_text_group ON silver_reviews(text_group_id);
CREATE INDEX idx_silver_product ON silver_reviews(product_name);
CREATE INDEX idx_silver_source_row ON silver_reviews(source_row_id);
CREATE INDEX idx_silver_split ON silver_reviews(split);

CREATE VIEW gold_model_ready AS
SELECT
    review_id,
    source_row_id,
    product_name,
    review_body,
    clean_text,
    review_rating,
    sentiment_label,
    char_len,
    split,
    text_group_id,
    has_rating_conflict,
    has_sentiment_conflict,
    is_empty_after_preprocessing
FROM silver_reviews;

CREATE VIEW gold_text_model_input AS
SELECT
    review_id,
    clean_text,
    sentiment_label,
    split,
    text_group_id
FROM silver_reviews;

CREATE VIEW analysis_star_rating_distribution AS
SELECT
    review_rating,
    COUNT(*) AS review_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM silver_reviews), 4) AS percentage
FROM silver_reviews
GROUP BY review_rating;

CREATE VIEW analysis_sentiment_distribution AS
SELECT
    sentiment_label,
    COUNT(*) AS review_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM silver_reviews), 4) AS percentage
FROM silver_reviews
GROUP BY sentiment_label;

CREATE VIEW analysis_product_statistics AS
SELECT
    product_name,
    COUNT(*) AS review_count,
    ROUND(AVG(review_rating), 4) AS average_rating,
    SUM(CASE WHEN sentiment_label = 'Olumlu' THEN 1 ELSE 0 END) AS positive_count,
    SUM(CASE WHEN sentiment_label = 'Nötr' THEN 1 ELSE 0 END) AS neutral_count,
    SUM(CASE WHEN sentiment_label = 'Olumsuz' THEN 1 ELSE 0 END) AS negative_count,
    ROUND(SUM(CASE WHEN sentiment_label = 'Olumlu' THEN 1.0 ELSE 0 END) * 100.0 / COUNT(*), 4)
        AS positive_percentage
FROM silver_reviews
GROUP BY product_name;

CREATE VIEW analysis_average_review_length AS
SELECT
    sentiment_label,
    COUNT(*) AS review_count,
    ROUND(AVG(raw_char_len), 4) AS average_raw_char_len,
    ROUND(AVG(char_len), 4) AS average_clean_char_len
FROM silver_reviews
GROUP BY sentiment_label;

CREATE VIEW analysis_duplicate_conflicts AS
SELECT
    COUNT(*) AS silver_record_count,
    COUNT(DISTINCT clean_text) AS unique_clean_text_count,
    COUNT(DISTINCT CASE WHEN has_rating_conflict = 1 THEN text_group_id END)
        AS rating_conflict_group_count,
    SUM(has_rating_conflict) AS rating_conflict_record_count,
    COUNT(DISTINCT CASE WHEN has_sentiment_conflict = 1 THEN text_group_id END)
        AS sentiment_conflict_group_count,
    SUM(has_sentiment_conflict) AS sentiment_conflict_record_count,
    SUM(CASE WHEN has_sentiment_conflict = 1 AND sentiment_label = 'Olumlu' THEN 1 ELSE 0 END)
        AS conflicting_positive_records,
    SUM(CASE WHEN has_sentiment_conflict = 1 AND sentiment_label = 'Nötr' THEN 1 ELSE 0 END)
        AS conflicting_neutral_records,
    SUM(CASE WHEN has_sentiment_conflict = 1 AND sentiment_label = 'Olumsuz' THEN 1 ELSE 0 END)
        AS conflicting_negative_records
FROM silver_reviews;

CREATE VIEW analysis_bronze_silver_accounting AS
SELECT
    (SELECT COUNT(*) FROM bronze_reviews) AS bronze_record_count,
    (SELECT COUNT(*) FROM silver_reviews) AS silver_record_count,
    CAST((SELECT value FROM etl_metadata WHERE key = 'exact_duplicate_rows_removed') AS INTEGER)
        AS exact_duplicate_rows_removed,
    (SELECT COUNT(*) FROM bronze_reviews) - (SELECT COUNT(*) FROM silver_reviews)
        AS bronze_minus_silver_record_count,
    (SELECT COUNT(*) FROM bronze_reviews) - (SELECT COUNT(*) FROM silver_reviews)
      - CAST((SELECT value FROM etl_metadata WHERE key = 'exact_duplicate_rows_removed') AS INTEGER)
        AS other_removed_record_count;
