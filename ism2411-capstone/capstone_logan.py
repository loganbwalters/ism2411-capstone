"""
ISM2411 Capstone — Finance Analysis
Author: Logan Walters
Date:   December 6th, 2026

Business Questions:
  1. Which industries default the most?
  2. Do borrowers with lower credit scores default more?
  3. Does the higher interest rate cover the risk of low credit scores?

AI Disclosure: [What, if anything, you used AI for]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
import pandas as pd

df = pd.read_csv("data/capstone_finance.csv")
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────

# make column names lowercase with underscores
df.columns = df.columns.str.lower().str.replace(" ", "_")

# drop loans with no date
df = df.dropna(subset=["application_date"])

# turn dates into real dates with the junk becoming blank
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")

# remove "$" and "," so money becomes numbers
df["loan_amount"] = df["loan_amount"].str.replace("$", "").str.replace(",", "").astype(float)
# Keep negative profits
df["profit"] = df["profit"].str.replace("$", "").str.replace(",", "").astype(float)

# remove fake 9999 employee counts
df = df[df["employees"] != 9999]

# fill blank credit scores with the middle value
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# fill blank regions with "Unknown"
df["region"] = df["region"].fillna("Unknown")

# fix industry spelling
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})

# remove duplicate loans
df = df.drop_duplicates()

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# 1 = defaulted, 0 = didn't
df["default"] = (df["loan_status"] == "Default").astype(int)

# put credit scores into groups
df["credit_group"] = pd.cut(df["credit_score"], bins=[0, 600, 650, 700, 750, 900], right=False)

# month and quarter of the application
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# question: Which industries default the most?

# default rate (%) for each industry, lowest to highest
q1 = df.groupby("industry")["default"].mean() * 100
q1 = q1.sort_values()
print(q1)

# ----Chart----
plt.figure(figsize=(8, 5))
plt.barh(q1.index, q1.values)
plt.title("Default Rate by Industry")
plt.xlabel("Default Rate (%)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q1_default_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: restaurants default at 19.8%, nearly 4x Healthcare's 5.0%,
# and lost the bank $4.5M, the biggest loss of any industry.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Do borrowers with lower credit scores default more?

# Default rate (%) for each credit score group
q2 = df.groupby("credit_group", observed=True)["default"].mean() * 100
print(q2)

# ----Chart----
plt.figure(figsize=(8, 5))
plt.bar(q2.index.astype(str), q2.values)
plt.title("Default Rate by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("charts/q2_default_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding:Borrowers under 600 default at 27.4%, more than 8x the
# 3.3% rate for scores of 750 and up.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: does the higher interest rate cover the risk of low credit scores?

# average interest rate and average profit per loan for each credit group
q3 = df.groupby("credit_group", observed=True)[["interest_rate", "profit"]].mean()
print(q3)

# ----Chart----
plt.figure(figsize=(8, 5))
plt.bar(q3.index.astype(str), q3["profit"])
plt.axhline(0, color="black")
plt.title("Average Profit per Loan by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Average Profit per Loan ($)")
plt.tight_layout()
plt.savefig("charts/q3_profit_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: borrowers under 600 pay 14.4% interest vs 7.2% for 750+,
# and they still lose the bank $5,590 per loan on average.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")