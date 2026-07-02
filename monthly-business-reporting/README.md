# Monthly Business Reporting

**A data pipeline that turns a raw, messy sales export into a clean monthly performance report — revenue trends, margin breakdown, top products, and customer behaviour, no spreadsheet wrangling required.**

This is the analysis engine behind Elara's *Monthly Business Reporting* service. Most small business owners have the data (Shopify, Xero, a spreadsheet export) but not the time to turn it into something they can act on by month-end. This project closes that gap end-to-end.

---

## The problem

A typical small e-commerce store generates a sales export every month that looks something like this: inconsistent date formats, occasional duplicate rows from webhook re-syncs, refunded orders mixed in with valid ones, no visibility into which products are actually profitable versus just popular.

This pipeline answers the questions that actually matter at month-end:

| Question | What it reveals |
|---|---|
| What did we make this month, and how did it move week to week? | Revenue trend, net of refunds |
| Which products are actually winning? | Top 5 by revenue — not assumption, the real numbers |
| Which products quietly aren't worth the shelf space? | Margin % by product, sorted lowest to highest |
| Are we retaining customers or just acquiring new ones? | Repeat purchase rate, AOV |

---

## Example output

Running the pipeline on a synthetic 1-month order export for a fictional e-commerce business (*Bloom & Co.*) surfaces the kind of finding a spreadsheet alone won't show you:

> The best-selling product by revenue — the Ceramic Pour-Over Set — had the **lowest margin percentage** of any product in the catalogue (40%), while the lowest-revenue product (Bamboo Cutting Board Set) carried the **highest margin** (58%). Total monthly revenue: R349,000 across 517 valid orders, with a 72.8% repeat customer rate.

That's the kind of insight that changes what gets promoted next month — invisible until the data is actually analysed.

![Monthly Report Dashboard](outputs/monthly_report_dashboard.png)

---

## How it works

```
data/
  bloomco_orders_raw.csv          ← synthetic, intentionally messy export
src/
  generate_data.py                ← builds the synthetic dataset
  analyze_sales.py                ← full analysis pipeline (the core engine)
outputs/
  monthly_report_dashboard.png    ← generated visual report
  product_performance.csv
```

### Pipeline steps

1. **Load & clean** — handles the same artifacts a real Shopify export has: mixed date formats, duplicate order rows from sync issues, casing inconsistencies on customer emails.
2. **Revenue summary** — total revenue and margin (refunded orders correctly excluded), average order value, weekly trend.
3. **Product performance** — revenue, margin, margin %, and units sold per product, ranked.
4. **Customer behaviour** — repeat purchase rate, new vs returning customer split.
5. **Visualisation** — renders all four views as a single dashboard image, matching Elara's report format.

### Why the data is synthetic, not real

This dataset is generated, not sourced from any real store — client sales data is confidential and was never going to be used here. The generator (`generate_data.py`) deliberately introduces realistic mess: mixed date formats, duplicate rows from webhook re-syncs, occasional discounts and refunds — the same issues a real Shopify or WooCommerce export has. The goal is a dataset that exercises the same cleaning and analysis logic a real client export would require.

---

## Run it yourself

```bash
pip install pandas numpy matplotlib

python3 src/generate_data.py     # builds data/bloomco_orders_raw.csv
python3 src/analyze_sales.py     # runs the full pipeline, saves outputs/
```

Output: a console summary of all metrics, plus a saved dashboard PNG and a product performance CSV in `outputs/`.

---

## Stack

Python · pandas · numpy · matplotlib

---

## About

Built by **Elara** — data-driven business support services.
This pipeline is the engine behind the Monthly Business Reporting offering.

📊 [elara-data.netlify.app](https://elara-data.netlify.app) · 📱 +27 83 782 5454 · ✉️ fanesamaku@gmail.com
