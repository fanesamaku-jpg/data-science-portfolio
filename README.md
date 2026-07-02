# Data Science Portfolio — Fanesa Maku

A collection of end-to-end data analysis projects covering customer analytics, sales performance, and business intelligence reporting — built as part of the IBM Data Science Professional Certificate, alongside real service offerings developed for Elara.

Each project includes data preparation, exploratory analysis, visualisation, modelling (where relevant), and a business insights report translating findings into concrete recommendations.

---

## Project 1: Customer Churn Analysis

**Folder:** `customer-churn-analysis/`

Predicts telecom customer churn and identifies the strongest drivers of customer loss using the IBM Telco Customer Churn dataset (7,043 customers, 21 features).

**What it covers:**
- Data cleaning and handling of missing values
- Exploratory analysis across contract type, tenure, services, and billing
- Two classification models compared: Logistic Regression and Random Forest
- Feature importance and ROC curve analysis
- Business insights report with revenue-at-risk estimates

**Key results:**
- Overall churn rate: 26.5%
- Best model: Logistic Regression — 79.6% accuracy, 0.84 AUC
- Estimated monthly revenue at risk: $139,131
- Strongest churn predictor: contract type (month-to-month churns at 42.7% vs. 2.8% for two-year contracts)

**Tech stack:** Python, pandas, numpy, matplotlib, seaborn, scikit-learn

**Outputs:** 7 charts covering churn distribution, contract type, monthly charges, tenure, service usage, feature importance, and model performance.

---

## Project 2: Sales Performance Analysis

**Folder:** `sales-performance/`

Analyses two years of transactional sales data across regions, channels, categories, and sales representatives to surface performance gaps and growth opportunities.

**What it covers:**
- Revenue, profit, and margin analysis across 2,000 transactions
- Regional, channel, and category performance comparison
- Sales rep performance benchmarking
- Discount impact on profit margin
- Seasonal/quarterly trend analysis

**Key results:**
- Total revenue analysed: R12,126,078 across 2 years
- Average profit margin: 49.0%
- Best-performing region: Gauteng (38% revenue concentration — flagged as a risk)
- Discounts above 15% measurably erode margin vs. no discount

**Tech stack:** Python, pandas, numpy, matplotlib, seaborn

**Outputs:** 6 charts covering monthly revenue trend, category performance, regional breakdown, sales rep performance, channel analysis, and discount impact.

---

## Project 3: Inbox Intelligence Report

**Folder:** `inbox-intelligence-report/`

Treats a business inbox as an unanalyzed operational dataset, surfacing revenue-relevant risk hidden inside response patterns, volume, and unanswered threads. This is the analysis engine behind Elara's Inbox Intelligence Report service offering.

**What it covers:**
- Response time by client category
- Email volume by day and hour vs. support coverage
- Action vs. noise ratio (how much of the inbox needs a real decision)
- Revenue at risk from missed SLAs and unanswered threads

**Key results (synthetic 60-day dataset):**
- Repeat clients had the slowest average response time (24.4 hrs) of any category — worse than brand-new inquiries
- R109,280.59 in deal value attached to threads that were never answered or breached a 48-hour SLA
- 63.6% of inbox volume required an actual decision; the rest was noise

**Tech stack:** Python, pandas, numpy, matplotlib

---

## Project 4: Monthly Business Reporting

**Folder:** `monthly-business-reporting/`

Converts raw order-level sales data into a monthly business report covering revenue, margin, product performance, and customer behaviour — the engine behind Elara's Monthly Business Reporting service, the lead offer in its commercial lineup.

**What it covers:**
- Revenue, margin, and average order value summary
- Top and bottom performing products by revenue and margin
- Repeat vs. new customer behaviour and repeat purchase rate
- Automated dashboard visualisation

**Key results (sample dataset):**
- Total revenue: R349,000 | Margin: 46.7%
- Repeat customer rate: 72.8%
- Clear separation of top-margin vs. low-margin products for pricing decisions

**Tech stack:** Python, pandas, numpy, matplotlib

---

## Setup

```bash
python3.11 -m pip install pandas numpy matplotlib seaborn scikit-learn
```

Run either project from within its folder:

```bash
python3.11 project1_customer_churn_analysis.py
python3.11 sales_performance_analysis.py
```

---

## About

Built by Fanesa Maku as part of the IBM Data Science Professional Certificate, with a focus on translating raw data into business-actionable recommendations — not just models and charts.
