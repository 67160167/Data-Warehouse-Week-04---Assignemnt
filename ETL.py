from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "retail_logs.csv"
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
DB_PATH = OUTPUT_DIR / "retail_warehouse.db"

"""ETL Pipeline ฉบับสมบูรณ์สำหรับ Instructor Demo

ลำดับ: Extract -> Transform Dimensions -> Transform Fact -> Create Schema -> Load -> Verify
"""


def clean_text(value: object, default: str = "Unknown") -> str:
    if pd.isna(value) or str(value).strip() == "":
        return default
    return " ".join(str(value).strip().split()).title()


def clean_store_code(value: object) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return "UNKNOWN"
    return str(value).strip().upper()


def clean_email(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip().lower()


def clean_number(value: object) -> float | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
    return float(cleaned) if cleaned else None


def parse_mixed_date(value: object) -> pd.Timestamp:
    text = "" if pd.isna(value) else str(value).strip()
    for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"]:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return parsed
    return pd.NaT


def extract() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]

    required = {
        "sale_id",
        "store_code",
        "branch",
        "province",
        "region",
        "product_name",
        "category",
        "sale_date",
        "quantity",
        "unit_price",
        "discount_percent",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    print(f"[Extract] raw rows={len(df):,}, duplicate sale_id={df.duplicated('sale_id').sum():,}")
    return df


def transform(df: pd.DataFrame):
    df = df.drop_duplicates(subset=["sale_id"], keep="first").copy()

    df["store_code"] = df["store_code"].apply(clean_store_code)
    df["branch"] = df["branch"].apply(clean_text)
    df["province"] = df["province"].apply(clean_text)
    df["region"] = df["region"].apply(clean_text)
    df["product_name"] = df["product_name"].apply(clean_text)
    df["category"] = df["category"].apply(clean_text)
    df["sale_date"] = df["sale_date"].apply(parse_mixed_date)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["unit_price"] = df["unit_price"].apply(clean_number)
    df["discount_percent"] = pd.to_numeric(df["discount_percent"], errors="coerce").fillna(0.0)
    df["discount_percent"] = df["discount_percent"].clip(lower=0.0, upper=100.0)

    df = df.dropna(subset=["sale_date", "unit_price"])
    df = df[(df["quantity"] > 0) & (df["unit_price"] >= 0)].copy()
    df["total_amount"] = (df["quantity"] * df["unit_price"] * (1 - df["discount_percent"] / 100)).round(2)

    store_candidates = df[["store_code", "branch", "province", "region"]].copy()
    store_candidates["_province_missing"] = store_candidates["province"].eq("Unknown")
    store_candidates["_region_missing"] = store_candidates["region"].eq("Unknown")
    dim_store = (
        store_candidates.sort_values([
            "store_code",
            "branch",
            "_province_missing",
            "_region_missing",
            "province",
            "region",
        ])
        .drop_duplicates(subset=["store_code", "branch"], keep="first")
        .drop(columns=["_province_missing", "_region_missing"])
        .reset_index(drop=True)
    )
    dim_store.insert(0, "store_id", range(1, len(dim_store) + 1))

    dim_product = (
        df[["product_name", "category"]]
        .drop_duplicates()
        .sort_values(["product_name", "category"])
        .reset_index(drop=True)
    )
    store_join_cols = ["store_code", "branch"]
    dim_product.insert(0, "product_id", range(1, len(dim_product) + 1))

    dim_date = (
        df[["sale_date"]]
        .drop_duplicates()
        .sort_values("sale_date")
        .reset_index(drop=True)
        .rename(columns={"sale_date": "full_date"})
    )
    dim_date["date_id"] = dim_date["full_date"].dt.strftime("%Y%m%d").astype(int)
    dim_date["day"] = dim_date["full_date"].dt.day
    dim_date["month"] = dim_date["full_date"].dt.month
    dim_date["month_name"] = dim_date["full_date"].dt.month_name()
    dim_date["quarter"] = "Q" + dim_date["full_date"].dt.quarter.astype(str)
    dim_date["year"] = dim_date["full_date"].dt.year
    dim_date = dim_date[["date_id", "full_date", "day", "month", "month_name", "quarter", "year"]]

    mapped = df.merge(dim_store, on=["store_code", "branch"], how="left", validate="many_to_one")
    mapped = mapped.merge(dim_product, on=["product_name", "category"], how="left", validate="many_to_one")
    mapped = mapped.merge(dim_date[["date_id", "full_date"]], left_on="sale_date", right_on="full_date", how="left", validate="many_to_one")

    fact_sales = mapped[
        ["sale_id", "store_id", "product_id", "date_id", "quantity", "unit_price", "discount_percent", "total_amount"]
    ].rename(columns={"sale_id": "transaction_id"})
    fact_sales = fact_sales.dropna(subset=["store_id", "product_id", "date_id"]).copy()
    fact_sales[["store_id", "product_id", "date_id"]] = fact_sales[["store_id", "product_id", "date_id"]].astype(int)

    print(
        f"[Transform] stores={len(dim_store)}, products={len(dim_product)}, dates={len(dim_date)}, facts={len(fact_sales)}"
    )
    return dim_store, dim_product, dim_date, fact_sales


def load(dim_store, dim_product, dim_date, fact_sales):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript("""
        DROP TABLE IF EXISTS fact_sales;
        DROP TABLE IF EXISTS dim_store;
        DROP TABLE IF EXISTS dim_product;
        DROP TABLE IF EXISTS dim_date;
        CREATE TABLE dim_store (
            store_id INTEGER PRIMARY KEY,
            store_code TEXT NOT NULL,
            branch TEXT NOT NULL,
            province TEXT NOT NULL,
            region TEXT NOT NULL,
            UNIQUE(store_code, branch)
        );
        CREATE TABLE dim_product (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            UNIQUE(product_name, category)
        );
        CREATE TABLE dim_date (
            date_id INTEGER PRIMARY KEY,
            full_date TEXT NOT NULL UNIQUE,
            day INTEGER NOT NULL,
            month INTEGER NOT NULL,
            month_name TEXT NOT NULL,
            quarter TEXT NOT NULL,
            year INTEGER NOT NULL
        );
        CREATE TABLE fact_sales (
            transaction_id TEXT PRIMARY KEY,
            store_id INTEGER NOT NULL REFERENCES dim_store(store_id),
            product_id INTEGER NOT NULL REFERENCES dim_product(product_id),
            date_id INTEGER NOT NULL REFERENCES dim_date(date_id),
            quantity INTEGER NOT NULL CHECK(quantity > 0),
            unit_price REAL NOT NULL CHECK(unit_price >= 0),
            discount_percent REAL NOT NULL CHECK(discount_percent >= 0),
            total_amount REAL NOT NULL CHECK(total_amount >= 0)
        );
        """)
        dim_store.to_sql("dim_store", conn, if_exists="append", index=False)
        dim_product.to_sql("dim_product", conn, if_exists="append", index=False)
        dim_date.to_sql("dim_date", conn, if_exists="append", index=False)
        fact_sales.to_sql("fact_sales", conn, if_exists="append", index=False)
        conn.commit()
    print(f"[Load] database={DB_PATH}")


def verify():
    sql = """
    SELECT s.store_code, s.branch, ROUND(SUM(f.total_amount), 2) AS total_sales
    FROM fact_sales f
    JOIN dim_store s ON f.store_id = s.store_id
    GROUP BY s.store_id, s.store_code, s.branch
    ORDER BY total_sales DESC
    LIMIT 5;
    """
    with sqlite3.connect(DB_PATH) as conn:
        result = pd.read_sql_query(sql, conn)
    print("[Verify] Top 5 stores")
    print(result.to_string(index=False))


if __name__ == "__main__":
    raw = extract()
    dimensions_and_fact = transform(raw)
    load(*dimensions_and_fact)
    verify()
    print("ETL Pipeline run successfully!")
