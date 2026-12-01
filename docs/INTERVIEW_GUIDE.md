# Interview Guide: how to explain this project

## 1. Resume entry (copy and paste)

**E-Commerce Sales, Customer Segmentation & Order-Risk Analysis** | Python, Pandas, NumPy, Matplotlib, Scikit-learn | GitHub: Rajkumar3754

- Cleaned and analysed **2M order records** (₹1,277 Cr) with Pandas and NumPy: removed 20K duplicates, handled missing values, validated order totals, and built KPI tables.
- Quantified **₹183 Cr (14.3%) revenue leakage** from cancellations and returns; found COD orders cancel at 3× the prepaid rate (10.4% vs 3.4%) and Fashion returns run at 14% vs ~4% elsewhere.
- Segmented **384K customers with RFM + KMeans** into 4 groups; showed 16% of customers generate 52% of revenue and identified a "Slipping Regulars" win-back pool worth 35% of revenue.
- Built a **revenue forecast (Linear Regression, trend + seasonality) with 3.2% MAPE** on held-out months, and a **Gradient Boosting order-risk model** (time-based split, ROC-AUC 0.63, 1.63× lift) with business recommendations.

*Shorter version (4 lines are fine for 1–2 years of experience; use 3 if space is tight):* keep bullets 1, 2 and 3.

**One-line pitch (for "tell me about a project"):**
"I analysed 2 million e-commerce orders to find where revenue was leaking, segmented customers with RFM clustering, forecast monthly revenue, and built a model to flag orders likely to be cancelled or returned, then turned it into recommendations like moving COD buyers to prepaid."

> **Be upfront that the data is synthetic.** Say: "I generated a realistic 2M-row dataset with a Python script so I could practise at production scale; the analysis and methods are exactly what I'd apply to real data." Interviewers respect this, and it shows you can also generate data with NumPy.

---

## 2. The 2-minute story (STAR style)

- **Situation:** a marketplace was losing money to cancellations and returns, with no view of customer value.
- **Task:** measure the leakage, segment customers, forecast revenue, and predict risky orders.
- **Action:** cleaned the data, built KPIs, ran RFM + KMeans, a regression forecast, and a classifier validated on future data.
- **Result:** ₹183 Cr leakage sized, COD and Fashion identified as the main causes, a 4-segment customer plan, a 3.2%-error forecast, and 7 prioritised recommendations.

---

## 3. What each step means (so you can explain it)

| Concept | Plain-English explanation | Where in the code |
|---|---|---|
| **Deduplication** | Same order appeared twice, which would double-count revenue. Dropped by `order_id`. | `drop_duplicates()` |
| **Missing values** | City and payment filled with "Unknown". Rating and delivery days left blank on purpose, because a cancelled order has no delivery or rating. Filling them would fake data. | Section 2 |
| **Realised revenue** | Only *Delivered* orders count. Cancelled and returned value is leakage. | Section 3 |
| **RFM** | Recency (days since last order), Frequency (number of orders), Monetary (total spend): a standard way to rank customers. | Section 5 |
| **Log + StandardScaler** | RFM values are skewed and on different scales. Log reduces skew; scaling stops large numbers dominating KMeans distance. | Section 5 |
| **KMeans** | Groups customers whose RFM looks similar. You choose K. | Section 5 |
| **Elbow / silhouette** | Two ways to pick K. Silhouette preferred K = 2, but I chose 4 because four groups are more actionable. A conscious trade-off. | `07_kmeans_k_selection.png` |
| **Linear Regression forecast** | Revenue = time trend + a month effect (seasonality via dummy variables). | Section 6 |
| **Time-based validation** | For forecasting and risk, train on the past and test on the future. A random split would leak future information. | Sections 6, 7 |
| **MAPE** | Mean absolute percentage error: forecast was off by 3.2% on average. | Section 6 |
| **Gradient Boosting** | Many small decision trees built one after another, each fixing the previous errors. Handles mixed data well. | Section 7 |
| **Logistic Regression baseline** | Simple model to compare against. If a complex model barely beats it (0.631 vs 0.630), the extra complexity isn't buying much. | Section 7 |
| **class_weight="balanced"** | Failures are only ~12% of orders, so the model is told to pay more attention to them. | Section 7 |
| **Data leakage** | I excluded rating and delivery days from the model because they only exist *after* the outcome. | Section 7 |
| **ROC-AUC** | Chance the model ranks a failing order above a normal one. 0.5 = random, 1.0 = perfect; mine is 0.63 (modest). | Section 7 |
| **Lift / gains** | Reviewing the riskiest 20% of orders catches 32.6% of failures, which is 1.63× better than random. | Gains chart |
| **Permutation importance** | Shuffle one feature; if performance drops a lot, that feature matters. Category and payment method dominated. | Section 7 |

---

## 4. Likely interview questions and answers

**Q: Why is your model's AUC only 0.63? Isn't that weak?**
A: Yes, it is modest, and I reported it honestly. Feature importance shows failures depend mainly on category and payment method; the other order-time features add almost nothing. In practice that means simple business rules (COD + high-value, Fashion) capture most of the signal. To improve it I would add customer history (past cancels), seller and pincode data. I'd rather show a validated modest result than an inflated one.

**Q: Why not a random train/test split?**
A: Orders are time-ordered. A random split lets the model see the future during training, which overstates performance. I trained on orders before July 2025 and tested on July–December 2025, as it would be used in real life.

**Q: How did you choose K = 4?**
A: Elbow and silhouette plots. Silhouette favoured K = 2, but two groups are too broad to act on. Four segments map to four different marketing actions, so I chose 4 and documented the trade-off.

**Q: Why did you leave rating as NaN instead of filling it?**
A: 12% of ratings were randomly missing, and cancelled orders never get a rating. Filling with the mean would create fake satisfaction data and bias averages. Pandas ignores NaN in means, so I kept them.

**Q: How did you handle the class imbalance?**
A: Failures are about 12% of orders. I used `class_weight="balanced"`, evaluated with ROC-AUC, PR-AUC and lift rather than accuracy (a model predicting "never fails" would be 88% accurate and useless).

**Q: What would you do with 2M rows if memory were limited?**
A: Read in chunks (`chunksize`), use smaller dtypes (`category`, `float32`), aggregate early, and sample for expensive steps. I already used a sample for silhouette scores and permutation importance.

**Q: How would a business user consume this?**
A: Export the summary tables (already in `outputs/`) into a Power BI dashboard with slicers for category, city and period, and schedule the refresh. That is the next step in my plan.

**Q: What is the single most valuable insight?**
A: COD cancellations. The cancelled COD value is ₹26.6 Cr, and moving it to the prepaid cancel rate would save about ₹17.9 Cr. It's actionable with a simple checkout change.

**Q: Is this real data?**
A: No, it's a synthetic dataset I generated with NumPy to mimic real business patterns. The pipeline (cleaning → KPIs → RFM → forecast → classifier) is exactly what I'd run on a real export.

---

## 5. Before the interview: checklist

- [ ] Run `generate_data.py` and `analysis.py` yourself once so you've seen it work.
- [ ] Open each chart and explain it aloud in 30 seconds.
- [ ] Be able to explain RFM, KMeans, and why you used a time-based split without looking at notes.
- [ ] Know these numbers: ₹183 Cr leakage, 10.4% vs 3.4% COD, 16% → 52% Champions, 3.2% MAPE, AUC 0.63.
- [ ] Push to GitHub with the README, then add the repo link to your resume and LinkedIn.
