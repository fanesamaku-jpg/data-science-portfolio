"""
Inbox Intelligence Report — Analysis Engine
=============================================
Takes a raw, messy inbox export (CSV) and produces a quantified
business risk report: response time gaps, volume patterns, the
action-vs-noise ratio, and an estimated revenue-at-risk figure.

This is the core engine behind Elara's Inbox Intelligence Report
service. Run end-to-end with:  python3 src/analyze_inbox.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

DATA_PATH = Path("/Users/brytonmaku/Desktop/data-science-portfolio/inbox-intelligence-report/data/bloomco_inbox_export_raw.csv")
OUT_DIR   = Path("/Users/brytonmaku/Desktop/data-science-portfolio/inbox-intelligence-report/outputs")
OUT_DIR.mkdir(exist_ok=True)

# ────────────────────────────────────────────────
# 1. LOAD + CLEAN
#    Real inbox exports are never clean. This step handles the
#    same issues you'd hit with a real Gmail/Outlook export.
# ────────────────────────────────────────────────
def load_and_clean(path):
    df = pd.read_csv(path)

    # Normalise inconsistent datetime formats (mixed ISO + dd/mm/yyyy)
    def parse_dt(val):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"):
            try:
                return pd.to_datetime(val, format=fmt)
            except (ValueError, TypeError):
                continue
        return pd.NaT

    df["received_at"] = df["received_at"].apply(parse_dt)

    # Normalise sender casing (export artifact)
    df["sender"] = df["sender"].str.lower().str.strip()

    # Drop exact duplicate rows (common export artifact)
    before = len(df)
    df = df.drop_duplicates(subset=["sender", "received_at", "subject"], keep="first")
    removed = before - len(df)

    # Fill blank subjects for downstream readability only
    df["subject"] = df["subject"].fillna("(no subject)")

    df["day_of_week"] = df["received_at"].dt.day_name()
    df["hour"] = df["received_at"].dt.hour

    print(f"Loaded {before} rows → cleaned to {len(df)} (removed {removed} duplicates)")
    return df


# ────────────────────────────────────────────────
# 2. METRIC 1 — Response time gaps by client category
# ────────────────────────────────────────────────
def response_time_by_category(df):
    summary = (
        df[df["needs_action"]]
        .groupby("category")["response_time_hours"]
        .agg(avg_response_hrs="mean", median_response_hrs="median", n="count")
        .round(1)
        .sort_values("avg_response_hrs", ascending=False)
    )
    return summary


# ────────────────────────────────────────────────
# 3. METRIC 2 — Volume patterns by day and hour
# ────────────────────────────────────────────────
def volume_by_day_hour(df):
    by_day = df.groupby("day_of_week").size().reindex(
        ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    ).fillna(0).astype(int)
    by_hour = df.groupby("hour").size().sort_index()
    return by_day, by_hour


# ────────────────────────────────────────────────
# 4. METRIC 3 — Action vs noise ratio
# ────────────────────────────────────────────────
def action_vs_noise(df):
    action_count = df["needs_action"].sum()
    noise_count  = (~df["needs_action"]).sum()
    total = len(df)
    return {
        "action_pct": round(action_count / total * 100, 1),
        "noise_pct": round(noise_count / total * 100, 1),
        "action_count": int(action_count),
        "noise_count": int(noise_count),
    }


# ────────────────────────────────────────────────
# 5. METRIC 4 — Estimated revenue at risk
#    Definition: deal value attached to threads that either
#    (a) never received a response, or
#    (b) took longer than a 48-hour response SLA.
# ────────────────────────────────────────────────
def revenue_at_risk(df, sla_hours=48):
    actionable = df[df["needs_action"] & df["estimated_deal_value_zar"].notna()]

    unanswered = actionable[actionable["response_time_hours"].isna()]
    slow       = actionable[actionable["response_time_hours"] > sla_hours]

    at_risk_df = pd.concat([unanswered, slow]).drop_duplicates(subset="email_id")
    total_at_risk = at_risk_df["estimated_deal_value_zar"].sum()

    return {
        "total_at_risk_zar": round(total_at_risk, 2),
        "n_threads_at_risk": len(at_risk_df),
        "n_unanswered": len(unanswered),
        "n_slow": len(slow),
        "detail": at_risk_df[["email_id","sender","category","response_time_hours","estimated_deal_value_zar"]]
    }


# ────────────────────────────────────────────────
# 6. VISUALS
# ────────────────────────────────────────────────
def make_visuals(df, by_day, by_hour, action_noise, risk):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor("#0F1521")
    accent_risk  = "#D9622B"
    accent_green = "#3D9A6A"
    accent_grey  = "#3A4A5E"

    # ── Top-left: response time by category ──
    ax = axes[0,0]
    rt = response_time_by_category(df)
    colors = [accent_risk if v > 24 else accent_green for v in rt["avg_response_hrs"]]
    ax.barh(rt.index, rt["avg_response_hrs"], color=colors)
    ax.set_title("Avg Response Time by Category (hrs)", fontsize=11, color="white", loc="left")
    ax.set_facecolor("#0F1521")
    ax.tick_params(colors="#8895A7", labelsize=9)
    ax.axvline(24, color="#8895A7", linestyle="--", linewidth=0.8)

    # ── Top-right: volume by hour ──
    ax = axes[0,1]
    ax.bar(by_hour.index, by_hour.values, color=accent_grey)
    peak_hr = by_hour.idxmax()
    ax.bar([peak_hr], [by_hour[peak_hr]], color=accent_risk)
    ax.set_title("Email Volume by Hour of Day", fontsize=11, color="white", loc="left")
    ax.set_facecolor("#0F1521")
    ax.tick_params(colors="#8895A7", labelsize=8)

    # ── Bottom-left: action vs noise donut ──
    ax = axes[1,0]
    sizes = [action_noise["action_count"], action_noise["noise_count"]]
    ax.pie(sizes, colors=[accent_risk, accent_grey], startangle=90,
           wedgeprops=dict(width=0.4, edgecolor="#0F1521"))
    ax.set_title(f"Action vs Noise — {action_noise['action_pct']}% needs action",
                 fontsize=11, color="white", loc="left")

    # ── Bottom-right: revenue at risk ──
    ax = axes[1,1]
    ax.axis("off")
    ax.text(0.5, 0.6, f"R{risk['total_at_risk_zar']:,.0f}", fontsize=34, fontweight="bold",
            color=accent_risk, ha="center", family="sans-serif")
    ax.text(0.5, 0.35, f"estimated revenue at risk", fontsize=11, color="#8895A7", ha="center")
    ax.text(0.5, 0.22, f"{risk['n_threads_at_risk']} threads · {risk['n_unanswered']} unanswered, {risk['n_slow']} slow",
            fontsize=9.5, color="#8895A7", ha="center")

    plt.tight_layout()
    out_path = OUT_DIR / "inbox_intelligence_dashboard.png"
    plt.savefig(out_path, dpi=150, facecolor="#0F1521")
    print(f"Saved dashboard → {out_path}")


# ────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_clean(DATA_PATH)

    rt_summary   = response_time_by_category(df)
    by_day, by_hour = volume_by_day_hour(df)
    an_summary   = action_vs_noise(df)
    risk_summary = revenue_at_risk(df)

    print("\n── Response Time by Category ──")
    print(rt_summary)

    print("\n── Volume by Day ──")
    print(by_day)

    print("\n── Action vs Noise ──")
    print(an_summary)

    print("\n── Revenue at Risk ──")
    print(f"R{risk_summary['total_at_risk_zar']:,.2f} across {risk_summary['n_threads_at_risk']} threads")
    print(risk_summary["detail"].head(10).to_string())

    make_visuals(df, by_day, by_hour, an_summary, risk_summary)

    # Export clean summary CSV for the report
    rt_summary.to_csv(OUT_DIR / "response_time_summary.csv")
    risk_summary["detail"].to_csv(OUT_DIR / "revenue_at_risk_detail.csv", index=False)
    print(f"\nAll outputs saved to {OUT_DIR}/")
