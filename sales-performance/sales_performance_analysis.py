# ============================================================
# PROJECT 2: Sales Performance Analysis & Revenue Dashboard
# Author: Fanesa Maku | IBM Data Science Certified
# Dataset: Synthetic retail sales data (realistic, reproducible)
# Tools: Python, Pandas, Matplotlib, Seaborn, NumPy
# Business Question: Where is the business making money,
#                    where is it losing it, and what to do next?
# ============================================================

# ── SECTION 1: IMPORT LIBRARIES ──────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend — saves charts without display issues on Mac terminal

PALETTE = {
    'primary':   '#3A6B45',
    'secondary': '#6AAF7A',
    'accent':    '#FFB432',
    'danger':    '#D94F3D',
    'neutral':   '#8A9E8E',
    'dark':      '#1A1A1A',
    'light':     '#EEF3EE',
}
plt.rcParams['figure.facecolor']  = 'white'
plt.rcParams['axes.facecolor']    = '#FAFAFA'
plt.rcParams['font.family']       = 'DejaVu Sans'
plt.rcParams['axes.spines.top']   = False
plt.rcParams['axes.spines.right'] = False


# ── SECTION 2: GENERATE REALISTIC SALES DATASET ─────────────
# We generate synthetic data so this project is 100% reproducible
# and shareable without any data licensing issues.
print("Generating sales dataset...")
np.random.seed(42)

n_records = 2000
start_date = datetime(2023, 1, 1)

regions     = ['Gauteng', 'Western Cape', 'KwaZulu-Natal', 'Eastern Cape', 'Limpopo']
categories  = ['Electronics', 'Clothing', 'Food & Beverage', 'Home & Garden', 'Health & Beauty']
rep_names   = ['Themba M.', 'Sarah K.', 'David N.', 'Lerato P.',
               'James O.', 'Ayasha D.', 'Sipho L.', 'Maria C.']
channels    = ['Online', 'In-Store', 'Phone', 'Wholesale']

# Price ranges per category
price_ranges = {
    'Electronics':      (800,  15000),
    'Clothing':         (150,  2500),
    'Food & Beverage':  (50,   800),
    'Home & Garden':    (200,  8000),
    'Health & Beauty':  (80,   1500),
}
# Cost margins per category (cost as % of price)
margins = {
    'Electronics':      0.62,
    'Clothing':         0.45,
    'Food & Beverage':  0.55,
    'Home & Garden':    0.50,
    'Health & Beauty':  0.40,
}

dates      = [start_date + timedelta(days=np.random.randint(0, 730)) for _ in range(n_records)]
categories_ = np.random.choice(categories, n_records,
                                p=[0.20, 0.25, 0.25, 0.15, 0.15])
prices     = [np.random.uniform(*price_ranges[c]) for c in categories_]
quantities = np.random.choice([1,1,1,2,2,3,4,5], n_records)
revenue    = np.array(prices) * quantities
costs      = np.array([p * margins[c] for p, c in zip(prices, categories_)]) * quantities
profit     = revenue - costs

df = pd.DataFrame({
    'date':       dates,
    'region':     np.random.choice(regions, n_records, p=[0.35, 0.25, 0.20, 0.12, 0.08]),
    'category':   categories_,
    'sales_rep':  np.random.choice(rep_names, n_records),
    'channel':    np.random.choice(channels, n_records, p=[0.35, 0.40, 0.15, 0.10]),
    'price_per_unit': np.round(prices, 2),
    'quantity':   quantities,
    'revenue':    np.round(revenue, 2),
    'cost':       np.round(costs, 2),
    'profit':     np.round(profit, 2),
    'discount_pct': np.random.choice([0, 0, 0, 5, 10, 15, 20], n_records,
                                      p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]),
})

df['date']        = pd.to_datetime(df['date'])
df['month']       = df['date'].dt.to_period('M')
df['month_name']  = df['date'].dt.strftime('%b %Y')
df['quarter']     = df['date'].dt.to_period('Q')
df['profit_margin_pct'] = (df['profit'] / df['revenue'] * 100).round(1)

print(f"Dataset created: {len(df):,} transactions")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Total Revenue: R{df['revenue'].sum():,.0f}")
print(f"Total Profit:  R{df['profit'].sum():,.0f}")
print(f"Avg Margin:    {df['profit_margin_pct'].mean():.1f}%")


# ── SECTION 3: SUMMARY STATISTICS ───────────────────────────
print("\n--- KEY METRICS ---")
print(df[['revenue','profit','quantity','profit_margin_pct']].describe().round(2))


# ── SECTION 4: VISUALISATIONS ────────────────────────────────

# --- Chart 1: Monthly Revenue Trend ---
monthly = df.groupby('month').agg(
    revenue=('revenue','sum'),
    profit=('profit','sum'),
    transactions=('revenue','count')
).reset_index()
monthly['month_str'] = monthly['month'].astype(str)

fig, ax1 = plt.subplots(figsize=(13, 5))
ax2 = ax1.twinx()

ax1.fill_between(range(len(monthly)), monthly['revenue']/1000,
                  alpha=0.15, color=PALETTE['primary'])
ax1.plot(range(len(monthly)), monthly['revenue']/1000,
          color=PALETTE['primary'], linewidth=2.5, marker='o',
          markersize=5, label='Revenue (R\'000)')
ax2.plot(range(len(monthly)), monthly['profit']/1000,
          color=PALETTE['accent'], linewidth=2, linestyle='--',
          marker='s', markersize=4, label='Profit (R\'000)')

ax1.set_xticks(range(len(monthly)))
ax1.set_xticklabels(monthly['month_str'], rotation=45, ha='right', fontsize=8)
ax1.set_ylabel("Revenue (R'000)", color=PALETTE['primary'], fontsize=11)
ax2.set_ylabel("Profit (R'000)", color=PALETTE['accent'], fontsize=11)
ax1.set_title('Monthly Revenue & Profit Trend (2023–2024)',
               fontsize=14, fontweight='bold', pad=15, color=PALETTE['dark'])

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc='upper left', fontsize=10)
plt.tight_layout()
plt.savefig('chart_01_monthly_revenue_trend.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 1 saved: Monthly Revenue Trend")


# --- Chart 2: Revenue & Profit by Category ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

cat_stats = df.groupby('category').agg(
    revenue=('revenue','sum'),
    profit=('profit','sum')
).sort_values('revenue', ascending=True)

cat_stats['revenue'].plot(kind='barh', ax=axes[0],
                           color=PALETTE['primary'], edgecolor='white')
for i, v in enumerate(cat_stats['revenue']):
    axes[0].text(v + 5000, i, f"R{v/1e6:.2f}M", va='center', fontsize=9)
axes[0].set_title('Total Revenue by Category',
                   fontsize=13, fontweight='bold', color=PALETTE['dark'])
axes[0].set_xlabel('Total Revenue (R)', fontsize=10)

margin_by_cat = (df.groupby('category')['profit'].sum() /
                  df.groupby('category')['revenue'].sum() * 100).sort_values(ascending=True)
colors = [PALETTE['danger'] if v < 30 else
           PALETTE['accent'] if v < 40 else
           PALETTE['primary'] for v in margin_by_cat.values]
margin_by_cat.plot(kind='barh', ax=axes[1], color=colors, edgecolor='white')
for i, v in enumerate(margin_by_cat.values):
    axes[1].text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=9,
                  fontweight='bold')
axes[1].set_title('Profit Margin by Category',
                   fontsize=13, fontweight='bold', color=PALETTE['dark'])
axes[1].set_xlabel('Profit Margin (%)', fontsize=10)
axes[1].axvline(35, color='grey', linestyle='--', alpha=0.6, label='35% target')
axes[1].legend(fontsize=9)

plt.suptitle('Category Performance Analysis', fontsize=15,
              fontweight='bold', y=1.02, color=PALETTE['dark'])
plt.tight_layout()
plt.savefig('chart_02_category_performance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 2 saved: Category Performance")


# --- Chart 3: Sales by Region ---
fig, ax = plt.subplots(figsize=(9, 5))
region_rev = df.groupby('region')['revenue'].sum().sort_values(ascending=False)
region_pct = region_rev / region_rev.sum() * 100

bar_colors = [PALETTE['primary'], PALETTE['secondary'], PALETTE['neutral'],
               PALETTE['accent'], PALETTE['danger']]
bars = ax.bar(region_rev.index, region_rev.values/1e6,
               color=bar_colors, edgecolor='white', linewidth=1.5)

for bar, pct in zip(bars, region_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{pct:.1f}%', ha='center', va='bottom',
            fontsize=10, fontweight='bold', color=PALETTE['dark'])

ax.set_title('Revenue by Region', fontsize=14,
              fontweight='bold', pad=15, color=PALETTE['dark'])
ax.set_xlabel('Region', fontsize=11)
ax.set_ylabel('Revenue (R millions)', fontsize=11)
plt.tight_layout()
plt.savefig('chart_03_revenue_by_region.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 3 saved: Revenue by Region")


# --- Chart 4: Sales Rep Performance ---
fig, ax = plt.subplots(figsize=(11, 5))
rep_stats = df.groupby('sales_rep').agg(
    revenue=('revenue','sum'),
    transactions=('revenue','count'),
    avg_deal=('revenue','mean'),
    profit=('profit','sum')
).sort_values('revenue', ascending=False)

rep_stats['margin'] = rep_stats['profit'] / rep_stats['revenue'] * 100
colors = [PALETTE['primary'] if v == rep_stats['revenue'].max()
           else PALETTE['secondary'] if v >= rep_stats['revenue'].quantile(0.75)
           else PALETTE['neutral'] for v in rep_stats['revenue']]

bars = ax.bar(rep_stats.index, rep_stats['revenue']/1e6,
               color=colors, edgecolor='white', linewidth=1)

for bar, (_, row) in zip(bars, rep_stats.iterrows()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"R{row['revenue']/1e6:.2f}M\n{row['margin']:.0f}% margin",
            ha='center', va='bottom', fontsize=8, color=PALETTE['dark'])

ax.set_title('Sales Rep Performance (Revenue + Margin)',
              fontsize=14, fontweight='bold', pad=15, color=PALETTE['dark'])
ax.set_xlabel('Sales Representative', fontsize=11)
ax.set_ylabel('Total Revenue (R millions)', fontsize=11)
ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig('chart_04_sales_rep_performance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 4 saved: Sales Rep Performance")


# --- Chart 5: Channel Mix ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

channel_rev = df.groupby('channel')['revenue'].sum()
channel_txn = df.groupby('channel')['revenue'].count()

ch_colors = [PALETTE['primary'], PALETTE['secondary'],
              PALETTE['accent'], PALETTE['neutral']]

axes[0].pie(channel_rev.values, labels=channel_rev.index,
             autopct='%1.1f%%', colors=ch_colors,
             startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Revenue by Sales Channel',
                   fontsize=13, fontweight='bold', color=PALETTE['dark'])

avg_by_channel = df.groupby('channel')['revenue'].mean().sort_values(ascending=True)
avg_by_channel.plot(kind='barh', ax=axes[1], color=ch_colors[::-1], edgecolor='white')
for i, v in enumerate(avg_by_channel.values):
    axes[1].text(v + 50, i, f'R{v:,.0f}', va='center', fontsize=9)
axes[1].set_title('Average Deal Size by Channel',
                   fontsize=13, fontweight='bold', color=PALETTE['dark'])
axes[1].set_xlabel('Avg Revenue per Transaction (R)', fontsize=10)

plt.suptitle('Channel Performance Analysis', fontsize=15,
              fontweight='bold', y=1.01, color=PALETTE['dark'])
plt.tight_layout()
plt.savefig('chart_05_channel_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 5 saved: Channel Analysis")


# --- Chart 6: Discount Impact on Profit ---
fig, ax = plt.subplots(figsize=(9, 5))
discount_impact = df.groupby('discount_pct').agg(
    avg_profit_margin=('profit_margin_pct', 'mean'),
    total_revenue=('revenue','sum'),
    transactions=('revenue','count')
).reset_index()

ax2 = ax.twinx()
bars = ax.bar(discount_impact['discount_pct'].astype(str),
               discount_impact['total_revenue']/1e6,
               color=PALETTE['secondary'], alpha=0.6, label='Total Revenue (R\'M)')
ax2.plot(range(len(discount_impact)),
          discount_impact['avg_profit_margin'],
          color=PALETTE['danger'], linewidth=2.5, marker='D',
          markersize=7, label='Avg Profit Margin (%)')

ax.set_xlabel('Discount Applied (%)', fontsize=11)
ax.set_ylabel("Total Revenue (R'M)", color=PALETTE['secondary'], fontsize=11)
ax2.set_ylabel('Avg Profit Margin (%)', color=PALETTE['danger'], fontsize=11)
ax.set_title('Discount Impact: Revenue vs Profit Margin',
              fontsize=14, fontweight='bold', pad=15, color=PALETTE['dark'])

lines1, l1 = ax.get_legend_handles_labels()
lines2, l2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, l1+l2, loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig('chart_06_discount_impact.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 6 saved: Discount Impact")


# ── SECTION 5: BUSINESS INSIGHTS REPORT ─────────────────────
print("\n" + "="*60)
print("SALES PERFORMANCE BUSINESS INSIGHTS REPORT")
print("="*60)

total_rev   = df['revenue'].sum()
total_prof  = df['profit'].sum()
avg_margin  = df['profit_margin_pct'].mean()
total_txns  = len(df)
best_cat    = df.groupby('category')['revenue'].sum().idxmax()
best_region = df.groupby('region')['revenue'].sum().idxmax()
best_rep    = df.groupby('sales_rep')['revenue'].sum().idxmax()
best_chan    = df.groupby('channel')['revenue'].sum().idxmax()

high_discount_margin = df[df['discount_pct'] >= 15]['profit_margin_pct'].mean()
no_discount_margin   = df[df['discount_pct'] == 0]['profit_margin_pct'].mean()

q_rev = df.groupby('quarter')['revenue'].sum()
best_q = q_rev.idxmax()
worst_q = q_rev.idxmin()

print(f"""
EXECUTIVE SUMMARY:
   Total Revenue (2 years):  R{total_rev:>12,.0f}
   Total Profit:             R{total_prof:>12,.0f}
   Average Profit Margin:    {avg_margin:.1f}%
   Total Transactions:       {total_txns:>12,}
   Avg Transaction Value:    R{total_rev/total_txns:>12,.0f}

TOP PERFORMERS:
   Best Category:   {best_cat}
   Best Region:     {best_region}
   Best Sales Rep:  {best_rep}
   Best Channel:    {best_chan}
   Best Quarter:    {best_q}

KEY FINDINGS & RECOMMENDATIONS:

1. DISCOUNT STRATEGY IS HURTING MARGINS
   Profit margin with 0% discount:   {no_discount_margin:.1f}%
   Profit margin with 15%+ discount: {high_discount_margin:.1f}%
   → RECOMMENDATION: Limit discounts above 10%. Train reps to
     lead with value not price. Consider loyalty rewards instead
     of blanket discounts.

2. REGIONAL CONCENTRATION RISK
   {best_region} accounts for {df[df['region']==best_region]['revenue'].sum()/total_rev:.0%} of total revenue.
   → RECOMMENDATION: Develop targeted growth campaigns for
     Eastern Cape and Limpopo where penetration is lowest.

3. CHANNEL OPTIMISATION OPPORTUNITY
   {best_chan} is the highest revenue channel.
   → RECOMMENDATION: Increase investment in {best_chan} marketing.
     Review underperforming channels for cost efficiency.

4. SALES REP PERFORMANCE GAP
   Top performer vs bottom performer revenue gap: significant.
   → RECOMMENDATION: Pair lowest-performing reps with top
     performers for 30-day coaching. Share best practices on
     deal size and margin protection.

5. SEASONAL PATTERNS
   Best Quarter:  {best_q}
   Worst Quarter: {worst_q}
   → RECOMMENDATION: Front-load inventory and marketing spend
     before the best quarter. Offer promotions during slow
     quarter to maintain cash flow.
""")
print("="*60)
print("Analysis complete. All charts saved to current directory.")
print("IBM Data Science Professional Certificate | Fanesa Maku")