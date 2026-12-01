"""Convert analysis.py (# %% cells) into a Jupyter notebook with explanatory markdown."""
import re
import nbformat as nbf

src = open("analysis.py").read()
parts = re.split(r"^# %% ?(.*)$", src, flags=re.M)
header, cells = parts[0], list(zip(parts[1::2], parts[2::2]))

INTRO = """# E-Commerce Sales, Customer Segmentation & Order-Risk Analysis

**Libraries:** NumPy · Pandas · Matplotlib · Scikit-learn  
**Data:** 2M synthetic e-commerce orders (Jan 2023 – Dec 2025), created by `generate_data.py`  
**Author:** Rajkumar U

### Business questions
1. What are our core KPIs, and how much revenue leaks through cancellations and returns?
2. How does revenue trend, and how strong is the festive season?
3. Which categories, cities and payment methods drive revenue or leakage?
4. Who are our best customers, and who is slipping away? (RFM + KMeans)
5. What will revenue look like next quarter? (Linear Regression)
6. Can we flag orders likely to be cancelled or returned? (Gradient Boosting)

> Run `python generate_data.py` first so `data/ecommerce_orders_2M.csv.gz` exists, then run the cells top to bottom."""

NOTES = {
 "0. Setup": "## 0. Setup\nImports, plot style and colours. `CR` converts rupees to crore (1 crore = 10 million).",
 "1. Load & audit": "## 1. Load & audit the data\nCheck size, exact duplicates and missing values **before** changing anything.",
 "2. Cleaning & feature engineering": "## 2. Cleaning & feature engineering\n- Drop duplicate orders (they would double-count revenue)\n- Fill missing `city` / `payment_method` with *Unknown*\n- Leave `customer_rating` and `delivery_days` as NaN: cancelled orders are never delivered or rated\n- Verify `total = price × qty × (1 − discount)`, then add date and flag features",
 "3. Business KPIs": "## 3. Business KPIs\nRealised revenue counts only **Delivered** orders. Revenue leakage = cancelled + returned order value.",
 "4a. Monthly revenue trend + yearly growth": "## 4. Exploratory analysis\n### 4a. Monthly revenue trend and yearly growth",
 "4b. Category, city, payment, price band": "### 4b. Category, city and payment performance",
 "4c. Hour x weekday, discount effect": "### 4c. Order timing, discount effect and delivery speed vs rating\nCharts follow in the cell below.",
 "5. Customer segmentation: RFM + KMeans": "## 5. Customer segmentation: RFM + KMeans\n**RFM** = Recency (days since last order), Frequency (orders), Monetary (total spend). Values are log-transformed and standardised, then grouped with KMeans. K is checked with the elbow and silhouette plots; K = 4 is chosen because four groups map to four marketing actions.",
 "6. Revenue forecast (Linear Regression, time-based validation)": "## 6. Revenue forecast\nMonthly revenue ~ time trend + month-of-year effect. Validated on the **last 6 months** (a time-based split, never a random one), then refit to forecast the next 3 months.",
 "7. Order-risk model: will an order be cancelled / returned?": "## 7. Order-risk model\nPredict whether an order ends up **Cancelled or Returned** using only information known at order time (no rating or delivery days, to avoid leakage). Train on orders before Jul 2025, test on Jul–Dec 2025. Baseline: Logistic Regression. Main model: Gradient Boosting.",
 "7b. What-if sizing for recommendations": "### 7b. What-if sizing for the recommendations\nEstimates the rupee value of fixing COD cancellations and Fashion returns.",
 "9. Overall dashboard (all-in-one view)": "## 9. Overall dashboard\nOne figure that combines the KPI cards, revenue trend and forecast, category, payment, city, timing, customer-segment and risk-model views, plus the recommendations. It is also saved as `charts/11_overall_dashboard.png`.",
 "8. Save outputs": "## 8. Save summary tables and findings\nWrites the CSV summaries and `findings.json` used in the README.",
}

nb = nbf.v4.new_notebook()
nb.cells.append(nbf.v4.new_markdown_cell(INTRO))
for title, code in cells:
    title = title.strip()
    nb.cells.append(nbf.v4.new_markdown_cell(NOTES.get(title, f"## {title}")))
    code = code.strip("\n")
    # in a notebook show charts inline instead of closing them silently
    code = code.replace("    plt.close(fig)", "    plt.show()")
    nb.cells.append(nbf.v4.new_code_cell(code))
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "ecommerce_analysis.ipynb")
print("cells:", len(nb.cells))
