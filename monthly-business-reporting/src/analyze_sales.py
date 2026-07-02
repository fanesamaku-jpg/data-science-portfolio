"""
Monthly Business Reporting — Analysis Engine
===============================================
Takes a raw, messy sales export (CSV) and produces a clean monthly
performance report: revenue trends, margin breakdown, top/bottom
products, and customer behaviour metrics.

This is the core engine behind Elara's Monthly Business Reporting
service. Run end-to-end with:  python3 src/analyze_sales.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("/Users/brytonmaku/Desktop/data-science-portfolio/monthly-business-reporting/data/bloomco_orders_raw.csv")
OUT_DIR   = Path("/Users/brytonmaku/Desktop/data-science-portfolio/monthly-business-reporting/outputs")
OUT_DIR.mkdir(exist_ok=True)


# ────────────────────────────────────────────────
# 1. LOAD + CLEAN
# ────────────────────────────────────────────────
def load_and_clean(path):
    df = pd.read_csv(path)

    def parse_dt(val):
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                return pd.to_datetime(val, format=fmt)
            except (ValueError, TypeError):
                continue
        return pd.NaT

    df["order_date"] = df["order_date"].apply(parse_dt)
    df["customer_email"] = df["customer_email"].str.lower().str.strip()

    before = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    removed = before - len(df)

    df["week"] = df["order_date"].dt.isocalendar().week
    df["day_of_week"] = df["order_date"].dt.day_name()

    print(f"Loaded {before} rows → cleaned to {len(df)} (removed {removed} duplicate orders)")
    return df


# ────────────────────────────────────────────────
# 2. REVENUE SUMMARY (excludes refunded orders)
# ────────────────────────────────────────────────
def revenue_summary(df):
    valid = df[~df["refunded"]]
    total_revenue = valid["gross_revenue_zar"].sum()
    total_margin  = valid["estimated_margin_zar"].sum()
    n_orders      = len(valid)
    aov           = total_revenue / n_orders if n_orders else 0
    refund_rate   = df["refunded"].mean() * 100

    weekly = valid.groupby("week")["gross_revenue_zar"].sum().sort_index()

    return {
        "total_revenue": round(total_revenue, 2),
        "total_margin": round(total_margin, 2),
        "margin_pct": round(total_margin / total_revenue * 100, 1) if total_revenue else 0,
        "n_orders": n_orders,
        "aov": round(aov, 2),
        "refund_rate_pct": round(refund_rate, 1),
        "weekly_revenue": weekly,
    }


# ────────────────────────────────────────────────
# 3. PRODUCT PERFORMANCE
# ────────────────────────────────────────────────
def product_performance(df):
    valid = df[~df["refunded"]]
    perf = (
        valid.groupby("product")
        .agg(
            revenue=("gross_revenue_zar", "sum"),
            margin=("estimated_margin_zar", "sum"),
            units_sold=("quantity", "sum"),
            orders=("order_id", "count"),
        )
        .round(2)
        .sort_values("revenue", ascending=False)
    )
    perf["margin_pct"] = (perf["margin"] / perf["revenue"] * 100).round(1)
    return perf


# ────────────────────────────────────────────────
# 4. CUSTOMER BEHAVIOUR
# ────────────────────────────────────────────────
def customer_behaviour(df):
    valid = df[~df["refunded"]]
    orders_per_customer = valid.groupby("customer_email").size()

    repeat_customers = (orders_per_customer > 1).sum()
    total_customers  = orders_per_customer.shape[0]
    repeat_rate = round(repeat_customers / total_customers * 100, 1) if total_customers else 0

    return {
        "total_customers": total_customers,
        "repeat_customers": repeat_customers,
        "repeat_rate_pct": repeat_rate,
        "new_customers": total_customers - repeat_customers,
    }


# ────────────────────────────────────────────────
# 5. VISUALS
# ────────────────────────────────────────────────
def make_visuals(rev, products_df, customers):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor("#0F1521")
    green = "#3D9A6A"
    teal  = "#00C2A8"
    grey  = "#3A4A5E"

    # ── Top-left: weekly revenue ──
    ax = axes[0,0]
    wk = rev["weekly_revenue"]
    ax.bar(wk.index.astype(str), wk.values, color=green)
    ax.set_title("Weekly Revenue (ZAR)", fontsize=11, color="white", loc="left")
    ax.set_facecolor("#0F1521")
    ax.tick_params(colors="#8895A7", labelsize=9)

    # ── Top-right: top 5 products by revenue ──
    ax = axes[0,1]
    top5 = products_df.head(5).sort_values("revenue")
    ax.barh(top5.index, top5["revenue"], color=teal)
    ax.set_title("Top 5 Products by Revenue", fontsize=11, color="white", loc="left")
    ax.set_facecolor("#0F1521")
    ax.tick_params(colors="#8895A7", labelsize=8)

    # ── Bottom-left: margin % by product ──
    ax = axes[1,0]
    margin_sorted = products_df.sort_values("margin_pct", ascending=False)
    colors = [green if v >= 50 else grey for v in margin_sorted["margin_pct"]]
    ax.barh(margin_sorted.index, margin_sorted["margin_pct"], color=colors)
    ax.set_title("Margin % by Product", fontsize=11, color="white", loc="left")
    ax.set_facecolor("#0F1521")
    ax.tick_params(colors="#8895A7", labelsize=8)
    ax.axvline(50, color="#8895A7", linestyle="--", linewidth=0.8)

    # ── Bottom-right: key numbers ──
    ax = axes[1,1]
    ax.axis("off")
    ax.text(0.5, 0.82, f"R{rev['total_revenue']:,.0f}", fontsize=30, fontweight="bold", color=green, ha="center")
    ax.text(0.5, 0.68, "total revenue this month", fontsize=10.5, color="#8895A7", ha="center")
    ax.text(0.5, 0.45, f"R{rev['aov']:,.0f} AOV", fontsize=16, color="white", ha="center")
    ax.text(0.5, 0.33, f"{customers['repeat_rate_pct']}% repeat customer rate", fontsize=13, color=teal, ha="center")
    ax.text(0.5, 0.18, f"{rev['n_orders']} orders · {rev['refund_rate_pct']}% refund rate", fontsize=10.5, color="#8895A7", ha="center")

    plt.tight_layout()
    out_path = OUT_DIR / "monthly_report_dashboard.png"
    plt.savefig(out_path, dpi=150, facecolor="#0F1521")
    print(f"Saved dashboard → {out_path}")


# ────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_clean(DATA_PATH)

    rev = revenue_summary(df)
    products_df = product_performance(df)
    customers = customer_behaviour(df)

    print("\n── Revenue Summary ──")
    for k, v in rev.items():
        if k != "weekly_revenue":
            print(f"{k}: {v}")

    print("\n── Top Products ──")
    print(products_df.head(5))

    print("\n── Bottom Products ──")
    print(products_df.tail(3))

    print("\n── Customer Behaviour ──")
    print(customers)

    make_visuals(rev, products_df, customers)

    products_df.to_csv(OUT_DIR / "product_performance.csv")
    print(f"\nAll outputs saved to {OUT_DIR}/")
