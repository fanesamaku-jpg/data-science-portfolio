"""
Generates a realistic, messy synthetic inbox dataset for Bloom & Co.,
a fictional e-commerce business. Designed to mimic real-world email
export data: inconsistent formatting, missing values, duplicates.
"""
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ── CONFIG ──
N_EMAILS = 420
START_DATE = datetime(2026, 4, 1)
END_DATE = datetime(2026, 5, 31)

client_categories = ["Repeat Client", "New Inquiry", "Wholesale", "Supplier", "Internal", "Newsletter/Noise"]
category_weights = [0.22, 0.28, 0.08, 0.06, 0.10, 0.26]

priority_clients = [
    "thandi@boutiquehaus.co.za", "marcus@retailgroupSA.com", "lerato@craftedgoods.co.za",
    "dean@urbanstylestore.com", "naledi@homewarescape.co.za"
]

subjects_by_category = {
    "Repeat Client": ["Re: Reorder for next month", "Quick question about my last order",
                      "Following up on quote", "Can we adjust delivery date?", "Re: Invoice #{}"],
    "New Inquiry": ["Interested in wholesale pricing", "Do you ship to Cape Town?",
                    "Product question", "Can I get a sample first?", "Pricing for bulk order"],
    "Wholesale": ["Wholesale account setup", "Re: Wholesale terms", "Bulk order — 200 units"],
    "Supplier": ["Stock delivery confirmation", "Invoice from supplier", "Re: Packaging order"],
    "Internal": ["Team sync notes", "Re: This week's numbers", "Marketing calendar draft"],
    "Newsletter/Noise": ["Your weekly Shopify digest", "New feature: Shopify Flow",
                          "Webinar invite: Growing your store", "Unsubscribe confirmation",
                          "Special offer just for you!"]
}

def random_timestamp():
    delta = END_DATE - START_DATE
    rand_seconds = random.randint(0, int(delta.total_seconds()))
    ts = START_DATE + timedelta(seconds=rand_seconds)
    if random.random() < 0.7:
        ts = ts.replace(hour=random.choice([8,9,10,11,13,14,15,16]))
    return ts

def random_response_hours(category, is_priority):
    if category in ("Newsletter/Noise", "Internal"):
        return np.nan
    if random.random() < 0.12:
        return np.nan
    if is_priority:
        base = np.random.gamma(2.0, 18)
    else:
        base = np.random.gamma(1.5, 12)
    return round(base, 1)

rows = []
for i in range(N_EMAILS):
    category = np.random.choice(client_categories, p=category_weights)
    sender_pool = priority_clients if (category == "Repeat Client" and random.random() < 0.4) else None
    sender = random.choice(sender_pool) if sender_pool else f"contact{random.randint(100,999)}@{random.choice(['gmail.com','outlook.com','yahoo.com','customerdomain.co.za'])}"
    is_priority = sender in priority_clients

    subj_template = random.choice(subjects_by_category[category])
    subject = subj_template.format(random.randint(1000,9999)) if "{}" in subj_template else subj_template

    ts = random_timestamp()
    resp_hours = random_response_hours(category, is_priority)

    deal_value = np.nan
    if category in ("Repeat Client", "New Inquiry", "Wholesale") and random.random() < 0.55:
        base_val = {"Repeat Client": 4200, "New Inquiry": 1800, "Wholesale": 12000}[category]
        deal_value = round(np.random.normal(base_val, base_val*0.3), 2)
        deal_value = max(deal_value, 200)

    needs_action = category not in ("Newsletter/Noise", "Internal")

    row = {
        "email_id": f"EM-{1000+i}",
        "received_at": ts.strftime("%Y-%m-%d %H:%M:%S") if random.random() > 0.03 else ts.strftime("%d/%m/%Y %H:%M"),
        "sender": sender if random.random() > 0.02 else sender.upper(),
        "category": category,
        "subject": subject,
        "needs_action": needs_action,
        "response_time_hours": resp_hours,
        "estimated_deal_value_zar": deal_value,
        "is_priority_client": is_priority,
    }
    rows.append(row)

df = pd.DataFrame(rows)

dupes = df.sample(6, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

blank_idx = df.sample(4, random_state=2).index
df.loc[blank_idx, "subject"] = np.nan

df = df.sample(frac=1, random_state=3).reset_index(drop=True)

df.to_csv("/Users/brytonmaku/Desktop/data-science-portfolio/inbox-intelligence-report/data/bloomco_inbox_export_raw.csv", index=False)
print(f"Generated {len(df)} rows (incl. {len(dupes)} intentional duplicates)")
print(df.head(8).to_string())
