# Inbox Intelligence Report

**A data pipeline that treats a business inbox as what it actually is: an unanalyzed operational dataset, and quantifies the revenue risk hiding inside it.**

This is the analysis engine behind Elara's *Inbox Intelligence Report* service. Most inbox tools optimise for organisation — folders, filters, a tidier view. This project does something different: it treats response patterns, volume, and unanswered threads as **operational risk data**, and converts that into a single, defensible number a business owner can act on.

---

## The problem

Every business inbox generates data continuously — who emailed, when, how long it took to respond, what it was worth. Almost nobody analyses it. The result is that revenue-relevant signals (a slow reply to a high-value repeat client, a quote that went quiet for three weeks) sit invisible inside thousands of unremarkable threads.

This project answers four questions a business owner has never had hard numbers for:

| Question | What it reveals |
|---|---|
| How fast do we respond, by client type? | Where the slowest response times are concentrated — and whether they're hitting the clients who matter most |
| When does email actually arrive? | Whether support coverage matches real demand, by day and hour |
| What % of the inbox needs a decision vs is noise? | How much of daily inbox time is genuinely productive |
| What's the revenue tied to slow or missed threads? | A single defensible number: estimated revenue at risk |

---

## Example output

Running the pipeline on a synthetic 60-day inbox export for a fictional e-commerce business (*Bloom & Co.*) surfaces a finding typical of what shows up in real client data:

> Repeat clients — the highest-value, most loyal segment — had the **slowest average response time** of any category (24.4 hrs), worse than brand-new inquiries. R109,281 in deal value was attached to threads that were either never answered or breached a 48-hour response SLA.

This is the kind of finding that's invisible from inside the inbox itself, and only becomes visible once the data is treated as data.

![Inbox Intelligence Dashboard](outputs/inbox_intelligence_dashboard.png)

---

## How it works

```
data/
  bloomco_inbox_export_raw.csv     ← synthetic, intentionally messy export
src/
  generate_data.py                 ← builds the synthetic dataset
  analyze_inbox.py                 ← full analysis pipeline (the core engine)
outputs/
  inbox_intelligence_dashboard.png ← generated visual report
  response_time_summary.csv
  revenue_at_risk_detail.csv
```

### Pipeline steps

1. **Load & clean** — handles the same mess a real inbox export has: inconsistent datetime formats, casing inconsistencies, exact duplicate rows, missing subjects.
2. **Response time by category** — groups action-required emails by client category and computes mean/median response time.
3. **Volume by day & hour** — surfaces when email actually arrives, to check against actual support coverage.
4. **Action vs noise ratio** — separates emails that require a decision from newsletters, internal threads, and other noise.
5. **Revenue at risk** — flags any actionable thread that was either never answered or breached a 48-hour SLA, and sums the estimated deal value attached to those threads.
6. **Visualisation** — renders all four metrics as a single dashboard image, matching Elara's report format.

### Why the data is synthetic, not real

This dataset is generated, not sourced from any real client — client inbox data is confidential by nature and was never going to be shared here. The generator (`generate_data.py`) deliberately introduces realistic mess: mixed date formats, duplicate rows, missing values, inconsistent casing — the same artifacts you'd hit exporting from Gmail or Outlook. The goal is a dataset that exercises the same cleaning and analysis logic a real client export would require, without compromising anyone's actual inbox.

---

## Run it yourself

```bash
pip install pandas numpy matplotlib

python3 src/generate_data.py     # builds data/bloomco_inbox_export_raw.csv
python3 src/analyze_inbox.py     # runs the full pipeline, saves outputs/
```

Output: a console summary of all four metrics, plus a saved dashboard PNG and two CSV exports in `outputs/`.

---

## Stack

Python · pandas · numpy · matplotlib

---

## About

Built by **Elara** — data-driven business support services.
This pipeline is the engine behind the Inbox Intelligence Report offering.

📊 [elara-data.netlify.app](https://elara-data.netlify.app) · 📱 +27 83 782 5454 · ✉️ fanesamaku@gmail.com
