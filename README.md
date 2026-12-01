# E-Commerce Sales, Customer Segmentation & Order-Risk Analysis

> End-to-end analysis of **2 million online orders (₹1,277 Cr, 2023–2025)** using **NumPy, Pandas, Matplotlib and Scikit-learn**: data cleaning, KPI reporting, RFM customer segmentation, revenue forecasting and a cancel/return risk model, ending in business recommendations.

**Author:** Rajkumar U | LinkedIn: linkedin.com/in/raj--kumar2001 | GitHub: Rajkumar3754

---

## 1. Business Problem

An Indian online marketplace sells across 8 categories in 12 cities. Leadership has three concerns:

1. **Revenue leakage:** a large share of order value is lost to cancellations and returns.
2. **Customer value:** marketing spend is spread evenly, and no one knows which customers actually drive revenue.
3. **Planning:** the operations and finance teams need a reliable revenue forecast for stock and staffing.

**Role:** MIS / Data Analyst,turn raw order data into decisions.

### Business Requirements

| # | Business question | Stakeholder | Technique used |
|---|---|---|---|
| BQ1 | What are our core KPIs (revenue, AOV, cancel and return rate)? | Management | Pandas aggregation |
| BQ2 | How is revenue trending, and how strong is the festive season? | Finance | Time-series grouping, Matplotlib |
| BQ3 | Which categories, cities and payment methods drive revenue or leakage? | Category / Ops | GroupBy, pivot tables |
| BQ4 | When do customers order? | Marketing | Hour × weekday heatmap |
| BQ5 | Who are our best customers, and who is slipping away? | CRM / Marketing | RFM + KMeans clustering |
| BQ6 | What will revenue look like next quarter? | Finance | Linear Regression (trend + seasonality) |
| BQ7 | Can we flag orders likely to be cancelled or returned before they ship? | Operations | Classification (Gradient Boosting) |

**Success criteria:** quantified leakage, named customer segments with actions, forecast error under 5%, and a risk model validated on *future* data.

---

## 2. Dataset

`ecommerce_orders_2M.csv.gz`: 2,020,000 rows (2,000,000 unique orders after removing 20,000 duplicates), 14 columns, Jan 2023 – Dec 2025.


| Column | Description |
|---|---|
| order_id, customer_id | Identifiers |
| order_datetime | Order timestamp |
| product_category | 8 categories (Electronics, Fashion, …) |
| unit_price, quantity, discount_pct, total_amount | Order value fields (₹) |
| payment_method | UPI, Credit/Debit Card, COD, Net Banking, Wallet |
| city, state | Customer location (12 cities) |
| order_status | Delivered, Shipped, Cancelled, Returned |
| delivery_days, customer_rating | Post-delivery fields (blank when cancelled / not rated) |

---

## 3. Tech Stack: what each library does here

| Library | Used for |
|---|---|
| **NumPy** | Vectorised data generation, log transforms for RFM, percentile thresholds, cumulative-gain calculation |
| **Pandas** | Cleaning, deduplication, feature engineering, groupby/pivot KPI tables, RFM aggregation |
| **Matplotlib** | 11 publication-style charts (trend, heatmap, ROC, gains, clusters) |
| **Scikit-learn** | `StandardScaler`, `KMeans` + silhouette, `LinearRegression`, `LogisticRegression`, `HistGradientBoostingClassifier`, `Pipeline`/`ColumnTransformer`, `permutation_importance`, metrics |

---

## 4. Approach

1. **Audit and clean:** removed 20,000 duplicate orders, filled missing city and payment with "Unknown", kept NaN for rating and delivery days (cancelled orders are never delivered), and verified `total = price × qty × (1 − discount)` with 0 mismatches.
2. **Feature engineering:** year, month, weekday, hour, weekend flag, price band, failure flag.
3. **KPIs and EDA:** revenue counted only on *Delivered* orders; leakage = cancelled + returned value.
4. **RFM segmentation:** Recency, Frequency, Monetary per customer → log transform → standardise → KMeans (K chosen with elbow + silhouette).
5. **Forecasting:** monthly revenue ~ time trend + month dummies, validated on the last 6 months (no random split).
6. **Risk model:** predicts Cancelled/Returned from order-time features only (no leakage from rating or delivery days), trained on orders before Jul 2025 and tested on Jul–Dec 2025.

---

## 5. Key Findings

### Overall dashboard (all-in-one view)
The notebook ends with a single dashboard that combines every view below: KPI cards, trend and forecast, category, payment, city, timing, customer segments and the risk model.

![Overall dashboard](charts/11_overall_dashboard.png)

There is also an interactive HTML version of this dashboard (`ecommerce_dashboard.html`).

### KPIs
| Metric | Value |
|---|---|
| Orders / unique customers | 2.0 M / 383,756 |
| Gross order value | ₹1,277 Cr |
| Realised revenue (delivered) | ₹1,061 Cr |
| Average order value | ₹6,386 |
| Cancellation / return rate | 4.6% / 7.0% |
| **Revenue leakage** | **₹183 Cr (14.3% of order value)**: ₹82 Cr cancelled + ₹101 Cr returned |

### 1. Growth is healthy and strongly seasonal
Delivered revenue grew from ₹301 Cr (2023) to ₹354 Cr (2024, +17.5%) and ₹407 Cr (2025, +15.0%). October and November alone give **23% of annual revenue**, and the average festive month is **38% above a normal month**. November is the peak.

![Monthly revenue](charts/01_monthly_revenue_trend.png)

### 2. Electronics is a revenue engine; Fashion is a returns problem
Electronics is only **16% of orders but 66% of revenue** (AOV ₹26.7K). Fashion has the most orders but a **14.2% return rate, more than 3× the ~4.2% of most other categories** (Electronics is next at 8.2%).

![Category performance](charts/02_category_performance.png)

### 3. Cash on Delivery triples cancellations
COD is 17% of orders and cancels at **10.4% vs 3.4% for prepaid methods**. UPI is the largest method (38% of orders).

![Payment analysis](charts/04_payment_analysis.png)

### 4. Delivery speed drives satisfaction, and tier-2 cities lag
Metro cities deliver in ~3 days vs ~5 days elsewhere, and the rating gap is **0.58 stars (4.29 vs 3.71)**. Rating and delivery days are strongly negatively correlated (r = −0.52); each extra delivery day costs roughly 0.3 stars.

![Discount and delivery](charts/06_discount_and_delivery_effect.png)

### 5. When customers order
Orders peak at **7–9 PM**, and weekends see **18% more orders per day** than weekdays.

![Heatmap](charts/05_order_time_heatmap.png)

### 6. Discounts of 15%+ lift basket size but also failures
Units per order rise from 1.67 to 1.87 at 15%+ discount (+12%), but failure rate climbs from ~11.3% to ~13.3% at 20%+, and average order value falls from ₹6,817 to ₹5,359 at 30% off. Deep discounts buy volume, not necessarily profit.

### 7. Customer segments (RFM + KMeans, K = 4)

| Segment | % customers | % revenue | Orders / customer | Days since last order | Action |
|---|---|---|---|---|---|
| **Champions** | 16.4% | **51.8%** | 12.5 | 54 | VIP perks, early access, protect at all costs |
| **Slipping Regulars** | 34.6% | 35.0% | 3.7 | 304 | Win-back campaigns: biggest recoverable pool |
| **Recent Buyers** | 22.4% | 10.9% | 3.6 | 45 | Nurture to a second and third order |
| **Lapsed Low-Value** | 26.7% | 2.4% | 1.6 | 456 | Low-cost email only, no paid spend |

The top 20% of customers generate **69.7% of revenue**.

![RFM](charts/08_rfm_segments.png)

> K = 4 was chosen for business usability. The silhouette score favours K = 2 (0.35 vs 0.30 for K = 4), but two groups would be too coarse for targeted campaigns. K-selection chart: `charts/07_kmeans_k_selection.png`.

### 8. Revenue forecast: 3.2% error on held-out months
A Linear Regression on trend + month seasonality, validated on the last 6 months, gives a **MAPE of 3.2%**. Forecast for Q1 2026: **Jan ₹36.9 Cr, Feb ₹32.6 Cr, Mar ₹34.8 Cr**.

![Forecast](charts/09_revenue_forecast.png)

### 9. Order-risk model (cancel / return)

| Metric (future test set, Jul–Dec 2025) | Gradient Boosting | Logistic Regression |
|---|---|---|
| ROC-AUC | **0.631** | 0.630 |
| Baseline failure rate | 11.9% | |
| Top 20% riskiest orders: precision | 19.5% (**1.63× lift**) | |
| Top 20% riskiest orders: share of all failures caught | **32.6%** | |

**Honest read:** this is a modest model, and the chart shows why. Failures are driven mostly by **product category** and **payment method**; time, city and quantity add almost nothing. The model's real value is confirming that two simple rules, *COD + high-value order* and *Fashion*, capture most of the signal, so business rules plus the model's risk score is a better design than the model alone.

![Model](charts/10_order_risk_model.png)

---

## 6. Recommendations

| Priority | Recommendation | Estimated impact* |
|---|---|---|
| 1 | **Nudge COD buyers to prepay** (small prepaid discount, UPI-first checkout) | Bringing COD cancellations down to the prepaid rate would save ≈ **₹17.9 Cr** of ₹26.6 Cr cancelled COD value |
| 2 | **Reduce Fashion returns** (size guides, better photos, fit reviews) | A 25% cut in Fashion returns ≈ **₹4.7 Cr** saved |
| 3 | **Win back Slipping Regulars** (35% of revenue, 304 days inactive) | Largest recoverable segment; target with personalised offers |
| 4 | **Protect Champions** (16% of customers, 52% of revenue) | Loyalty tier, priority delivery |
| 5 | **Fix tier-2 delivery times** (5 days vs 3) | Closes a 0.58-star rating gap |
| 6 | **Stock up and staff for Oct–Nov;** run campaigns at 7–9 PM and on weekends | Aligns inventory and ad spend with demand |
| 7 | **Cap discounts at ~15%** | Beyond that, basket value falls and failures rise |

\*Estimates are 3-year totals on this dataset and rest on stated assumptions; they size the opportunity and are not guarantees.

---

## 7. How to Run

```bash
git clone <your-repo-url> && cd ecommerce-sales-analysis
pip install -r requirements.txt
python generate_data.py     # creates data/ecommerce_orders_2M.csv.gz (~1 min)
python analysis.py          # runs the full analysis, writes charts/ and outputs/
```

Prefer Jupyter? Open `ecommerce_analysis.ipynb` (`jupyter notebook`) and run the cells top to bottom; it contains the same analysis with explanations and the charts already shown. `analysis.py` is the same code as a script. Runtime is a few minutes and needs about 4 GB RAM.

## 8. Project Structure

```
ecommerce-sales-analysis/
├── README.md
├── requirements.txt
├── generate_data.py        # synthetic dataset generator
├── ecommerce_analysis.ipynb # Jupyter notebook with explanations and charts
├── analysis.py             # same analysis as a script
├── build_notebook.py       # builds the notebook from analysis.py
├── charts/                 # 11 PNG charts used in this README
├── outputs/                # KPI tables, segment summary, findings.json
├── docs/INTERVIEW_GUIDE.md # how to explain this project
└── data/                   # generated dataset (git-ignored)
```

## 9. Limitations and Next Steps

- Synthetic data: relationships are simulated, so real data would show messier patterns.
- The risk model is modest (AUC 0.63). Next: add customer history features (past cancels, tenure), seller and pincode data, and tune the threshold using the cost of a failed order.
- Forecast uses a simple linear model. Next: compare with Prophet or SARIMA and add holiday-calendar features.
- Build a **Power BI dashboard** on `outputs/` tables for management reporting.
