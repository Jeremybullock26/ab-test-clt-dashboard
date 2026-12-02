"""Clean Online Retail II into analysis-ready tables in data/processed/.

Outputs
-------
transactions_clean.parquet : one row per (cleaned) invoice line
customers.parquet          : one row per customer -- this is the CLT "population"
cleaning_log.json          : row counts removed at each step

Customer-level metrics (the A/B-test style metrics compared in the dashboard)
---------------------------------------------------------------------------
is_repeat    : 1 if the customer placed >= 2 orders, else 0  (binary, "click-like")
n_orders     : number of distinct (non-cancelled) orders     (count)
revenue      : net revenue in GBP = purchases minus returns  (heavy-tailed)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
RAW_CACHE = ROOT / "data" / "raw" / "transactions_raw.parquet"
OUT_DIR = ROOT / "data" / "processed"

# Real products have a 5-digit stock code, optionally followed by letters
# (e.g. 85123A), plus a few legacy product codes (DCGS..., SP1002).
# Everything else is postage, fees, manual adjustments, bank charges,
# samples, gift vouchers, tests, etc. -- not customer purchase behaviour.
PRODUCT_CODE = r"^(?:\d{5}[A-Za-z]*|DCGS\w+|SP1002)$"


def load_raw() -> pd.DataFrame:
    """Read both Excel sheets (slow, ~1 min) and cache them as parquet."""
    if RAW_CACHE.exists():
        return pd.read_parquet(RAW_CACHE)
    sheets = pd.read_excel(
        RAW_XLSX,
        sheet_name=None,
        dtype={"Invoice": str, "StockCode": str, "Description": str},
    )
    df = pd.concat(sheets.values(), ignore_index=True)
    df.to_parquet(RAW_CACHE, index=False)
    return df


def clean_transactions(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    log["raw_rows"] = len(df)
    df = df.rename(
        columns={
            "Invoice": "invoice",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    )

    # Types
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["quantity"] = df["quantity"].astype(np.int64)
    df["price"] = df["price"].astype(float)

    # The two sheets overlap (early Dec 2010) and the source has repeated
    # lines, so drop exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates()
    log["dropped_exact_duplicates"] = before - len(df)

    # Per-customer metrics need a customer ID.
    before = len(df)
    df = df[df["customer_id"].notna()].copy()
    df["customer_id"] = df["customer_id"].astype(np.int64)
    log["dropped_missing_customer_id"] = before - len(df)

    # Keep only real products.
    before = len(df)
    df = df[df["stock_code"].str.match(PRODUCT_CODE)]
    log["dropped_non_product_codes"] = before - len(df)

    # Free / zero-priced lines carry no revenue information.
    before = len(df)
    df = df[df["price"] > 0]
    log["dropped_nonpositive_price"] = before - len(df)

    # Cancellations are invoices starting with "C" and have negative
    # quantity. We KEEP them so they net against the original order: the
    # dataset's two largest orders (80,995 and 74,215 units) were each
    # cancelled straight away and would otherwise be fake revenue.
    df["is_cancellation"] = df["invoice"].str.startswith("C")
    bad_sign = (df["is_cancellation"] & (df["quantity"] > 0)) | (
        ~df["is_cancellation"] & (df["quantity"] <= 0)
    )
    log["dropped_inconsistent_sign"] = int(bad_sign.sum())
    df = df[~bad_sign]

    df["line_revenue"] = df["quantity"] * df["price"]
    log["clean_rows"] = len(df)
    return df.reset_index(drop=True)


def build_customers(tx: pd.DataFrame, log: dict) -> pd.DataFrame:
    purchases = tx[~tx["is_cancellation"]]
    cust = pd.DataFrame(
        {
            "revenue": tx.groupby("customer_id")["line_revenue"].sum(),
            "gross_revenue": purchases.groupby("customer_id")["line_revenue"].sum(),
            "n_orders": purchases.groupby("customer_id")["invoice"].nunique(),
            "first_order": purchases.groupby("customer_id")["invoice_date"].min(),
            "country": tx.groupby("customer_id")["country"].agg(
                lambda s: s.mode().iat[0]
            ),
        }
    )
    cust["n_orders"] = cust["n_orders"].fillna(0).astype(np.int64)
    cust["gross_revenue"] = cust["gross_revenue"].fillna(0.0)

    # Customers whose net revenue is <= 0 only have returns in the window
    # (their purchase was before Dec 2009) or returned everything. They
    # aren't meaningful "users with revenue", so exclude them.
    cust["revenue"] = cust["revenue"].round(2)
    before = len(cust)
    cust = cust[(cust["revenue"] > 0) & (cust["n_orders"] > 0)].copy()
    log["customers_before_filter"] = before
    log["dropped_customers_nonpositive_net"] = before - len(cust)

    cust["is_repeat"] = (cust["n_orders"] >= 2).astype(np.int8)
    log["customers"] = len(cust)
    return cust.reset_index()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    tx = clean_transactions(load_raw(), log)
    cust = build_customers(tx, log)

    tx.to_parquet(OUT_DIR / "transactions_clean.parquet", index=False)
    cust.to_parquet(OUT_DIR / "customers.parquet", index=False)
    (OUT_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2))

    for k, v in log.items():
        print(f"{k:>36}: {v:,}")


if __name__ == "__main__":
    main()
