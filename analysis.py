"""
E-Commerce Sales, Customer & Order-Risk Analysis
-------------------------------------------------
Libraries: NumPy | Pandas | Matplotlib | Scikit-learn

Run:  python generate_data.py   (once, creates the dataset)
      python analysis.py        (runs everything, saves charts/ and outputs/)

Sections (each marked with  # %%  so it also runs cell-by-cell in VS Code / Jupyter)
  1. Load & audit data
  2. Data cleaning & feature engineering
  3. Business KPIs
  4. Exploratory analysis (sales, category, city, payment, time, discount)
  5. Customer segmentation  (RFM + KMeans)
  6. Revenue forecasting    (Linear Regression, time-based validation)
  7. Order-risk prediction  (cancel / return classifier)
  8. Save summary outputs
"""
# %% 0. Setup
import json
import warnings

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, mean_absolute_percentage_error,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")
RNG = 42
CR = 1e7  # 1 crore = 10 million rupees
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
    "axes.titleweight": "bold", "axes.titlesize": 13, "font.size": 10,
})
BLUE, ORANGE, GREEN, RED, GREY = "#2563eb", "#f59e0b", "#16a34a", "#dc2626", "#6b7280"
F = {}  # findings dictionary -> saved to outputs/findings.json


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"charts/{name}.png", bbox_inches="tight")
    plt.close(fig)


# %% 1. Load & audit
df = pd.read_csv("data/ecommerce_orders_2M.csv.gz")
F["raw_rows"] = len(df)
F["duplicate_rows"] = int(df.duplicated().sum())
F["missing"] = df.isna().sum()[lambda s: s > 0].to_dict()
print(f"Raw rows: {len(df):,} | exact duplicates: {F['duplicate_rows']:,}")
print("Missing values:\n", df.isna().sum()[lambda s: s > 0])

# %% 2. Cleaning & feature engineering
df = df.drop_duplicates().reset_index(drop=True)
assert df["order_id"].is_unique
df["order_datetime"] = pd.to_datetime(df["order_datetime"])
df["city"] = df["city"].fillna("Unknown")
df["payment_method"] = df["payment_method"].fillna("Unknown")
# rating / delivery_days stay NaN on purpose: cancelled orders are never delivered or rated

# sanity check: total = price x qty x (1 - discount)
calc = (df.unit_price * df.quantity * (1 - df.discount_pct / 100)).round(2)
F["amount_mismatch_rows"] = int((calc - df.total_amount).abs().gt(0.05).sum())

df["order_date"] = df["order_datetime"].dt.normalize()
df["year"] = df["order_datetime"].dt.year
df["month"] = df["order_datetime"].dt.month
df["year_month"] = df["order_datetime"].dt.to_period("M")
df["weekday"] = df["order_datetime"].dt.dayofweek          # 0 = Monday
df["hour"] = df["order_datetime"].dt.hour
df["is_weekend"] = (df["weekday"] >= 5).astype(int)
df["is_delivered"] = (df["order_status"] == "Delivered")
df["is_failed"] = df["order_status"].isin(["Cancelled", "Returned"])
df["price_band"] = pd.cut(df["unit_price"], [0, 500, 2000, 10000, np.inf],
                          labels=["<500", "500-2K", "2K-10K", ">10K"])
F["clean_rows"] = len(df)
print(f"Clean rows: {len(df):,} | amount mismatches: {F['amount_mismatch_rows']}")

# %% 3. Business KPIs
placed = df["total_amount"].sum()
delivered = df.loc[df.is_delivered, "total_amount"].sum()
lost_cancel = df.loc[df.order_status == "Cancelled", "total_amount"].sum()
lost_return = df.loc[df.order_status == "Returned", "total_amount"].sum()
F["kpi"] = {
    "orders": int(len(df)),
    "customers": int(df.customer_id.nunique()),
    "gross_order_value_cr": round(placed / CR, 1),
    "realised_revenue_cr": round(delivered / CR, 1),
    "avg_order_value": round(df.total_amount.mean(), 0),
    "cancel_rate_pct": round((df.order_status == "Cancelled").mean() * 100, 2),
    "return_rate_pct": round((df.order_status == "Returned").mean() * 100, 2),
    "revenue_lost_cancel_cr": round(lost_cancel / CR, 1),
    "revenue_lost_return_cr": round(lost_return / CR, 1),
    "revenue_leakage_pct": round((lost_cancel + lost_return) / placed * 100, 2),
    "avg_rating": round(df.customer_rating.mean(), 2),
    "avg_delivery_days": round(df.delivery_days.mean(), 2),
}
print(json.dumps(F["kpi"], indent=2))

# %% 4a. Monthly revenue trend + yearly growth
monthly = (df[df.is_delivered].groupby("year_month")
           .agg(revenue=("total_amount", "sum"), orders=("order_id", "count"),
                customers=("customer_id", "nunique")).reset_index())
monthly["aov"] = monthly.revenue / monthly.orders
yearly = df[df.is_delivered].groupby("year").total_amount.sum()
F["yearly_revenue_cr"] = (yearly / CR).round(1).to_dict()
F["yoy_growth_pct"] = {int(y): round((yearly[y] / yearly[y - 1] - 1) * 100, 1) for y in yearly.index[1:]}
mm = df[df.is_delivered].groupby("month").total_amount.sum()
F["peak_month"] = int(mm.idxmax())
F["festive_share_pct"] = round(mm.loc[[10, 11]].sum() / mm.sum() * 100, 1)
F["festive_vs_avg_month_pct"] = round((mm.loc[[10, 11]].mean() / mm.mean() - 1) * 100, 1)

# %% 4b. Category, city, payment, price band
cat = (df.groupby("product_category")
       .agg(revenue=("total_amount", lambda s: s[df.loc[s.index, "is_delivered"]].sum()),
            orders=("order_id", "count"), aov=("total_amount", "mean"),
            cancel=("order_status", lambda s: (s == "Cancelled").mean() * 100),
            ret=("order_status", lambda s: (s == "Returned").mean() * 100),
            rating=("customer_rating", "mean")).sort_values("revenue", ascending=False))
cat["share_pct"] = cat.revenue / cat.revenue.sum() * 100
F["category"] = cat.round(2).reset_index().to_dict("records")

city = (df.groupby("city").agg(revenue=("total_amount", lambda s: s[df.loc[s.index, "is_delivered"]].sum()),
                               orders=("order_id", "count"), delivery_days=("delivery_days", "mean"),
                               rating=("customer_rating", "mean")).sort_values("revenue", ascending=False))
city["share_pct"] = city.revenue / city.revenue.sum() * 100
F["city"] = city.round(2).reset_index().to_dict("records")

pay = (df.groupby("payment_method")
       .agg(orders=("order_id", "count"),
            cancel=("order_status", lambda s: (s == "Cancelled").mean() * 100),
            ret=("order_status", lambda s: (s == "Returned").mean() * 100)))
pay["order_share_pct"] = pay.orders / pay.orders.sum() * 100
F["payment"] = pay.round(2).reset_index().to_dict("records")

# %% 4c. Hour x weekday, discount effect
heat = df.pivot_table(index="weekday", columns="hour", values="order_id", aggfunc="count")
F["peak_hours"] = [int(h) for h in heat.sum().nlargest(3).index]
F["weekend_order_lift_pct"] = round(
    (df[df.is_weekend == 1].groupby("order_date").size().mean()
     / df[df.is_weekend == 0].groupby("order_date").size().mean() - 1) * 100, 1)

disc = df.groupby("discount_pct").agg(orders=("order_id", "count"), avg_qty=("quantity", "mean"),
                                      aov=("total_amount", "mean"),
                                      fail=("is_failed", "mean")).reset_index()
disc["fail"] *= 100
F["discount"] = disc.round(2).to_dict("records")

# Delivery speed vs rating
dr = df.dropna(subset=["customer_rating", "delivery_days"]).groupby("delivery_days").customer_rating.mean()
F["rating_by_delivery_days"] = dr.round(2).to_dict()
F["rating_corr_delivery"] = round(df[["delivery_days", "customer_rating"]].corr().iloc[0, 1], 3)

# ---- charts for section 4 ----
fig, ax = plt.subplots(figsize=(10, 4.3))
ax.plot(monthly.year_month.dt.to_timestamp(), monthly.revenue / CR, color=BLUE, lw=2.2, marker="o", ms=3.5)
ax.set_title("Monthly Realised Revenue (Delivered Orders)")
ax.set_ylabel("Revenue (Rs. Crore)")
ax.fill_between(monthly.year_month.dt.to_timestamp(), monthly.revenue / CR, alpha=.12, color=BLUE)
save(fig, "01_monthly_revenue_trend")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
c = cat.sort_values("revenue")
axes[0].barh(c.index, c.revenue / CR, color=BLUE)
axes[0].set_title("Revenue by Category (Rs. Cr)")
for i, v in enumerate(c.share_pct):
    axes[0].text(c.revenue.iloc[i] / CR, i, f"  {v:.0f}%", va="center", fontsize=9)
x = np.arange(len(cat))
axes[1].bar(x - .2, cat.cancel, .4, label="Cancel %", color=ORANGE)
axes[1].bar(x + .2, cat.ret, .4, label="Return %", color=RED)
axes[1].set_xticks(x, cat.index, rotation=35, ha="right")
axes[1].set_title("Cancellation & Return Rate by Category")
axes[1].legend()
save(fig, "02_category_performance")

fig, ax = plt.subplots(figsize=(9, 4.3))
cc = city.sort_values("revenue", ascending=False)
ax.bar(cc.index, cc.revenue / CR, color=GREEN)
ax.set_xticklabels(cc.index, rotation=35, ha="right")
ax.set_title("Revenue by City (Rs. Crore)")
save(fig, "03_city_revenue")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
p = pay.sort_values("orders", ascending=False)
axes[0].pie(p.orders, labels=p.index, autopct="%1.0f%%", startangle=90, pctdistance=.8,
            colors=plt.cm.Blues(np.linspace(.85, .3, len(p))))
axes[0].set_title("Orders by Payment Method")
pc = pay.sort_values("cancel", ascending=False)
axes[1].bar(pc.index, pc.cancel, color=[RED if i == "Cash on Delivery" else GREY for i in pc.index])
axes[1].set_xticklabels(pc.index, rotation=35, ha="right")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
axes[1].set_title("Cancellation Rate by Payment Method")
save(fig, "04_payment_analysis")

fig, ax = plt.subplots(figsize=(10, 3.8))
im = ax.imshow(heat.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(24), range(24))
ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.grid(False)
ax.set_xlabel("Hour of day")
ax.set_title("When Do Customers Order? (Order Volume Heatmap)")
fig.colorbar(im, ax=ax, label="Orders")
save(fig, "05_order_time_heatmap")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(disc.discount_pct, disc.avg_qty, marker="o", color=BLUE)
axes[0].set_title("Avg Units per Order vs Discount")
axes[0].set_xlabel("Discount %")
axes[1].bar(dr.index.astype(int), dr.values, color=ORANGE)
axes[1].set_title("Avg Rating vs Delivery Days")
axes[1].set_xlabel("Delivery days")
axes[1].set_ylim(1, 5)
save(fig, "06_discount_and_delivery_effect")

# %% 5. Customer segmentation: RFM + KMeans
d = df[df.is_delivered]
snapshot = d.order_date.max() + pd.Timedelta(days=1)
rfm = d.groupby("customer_id").agg(recency=("order_date", lambda s: (snapshot - s.max()).days),
                                   frequency=("order_id", "count"),
                                   monetary=("total_amount", "sum"))
X = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))

ks, inertia, sil = range(2, 9), [], []
sample = np.random.default_rng(RNG).choice(len(X), 20000, replace=False)
for k in ks:
    km = KMeans(k, n_init=5, random_state=RNG).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X[sample], km.labels_[sample]))
K = 4
rfm["cluster"] = KMeans(K, n_init=10, random_state=RNG).fit_predict(X)
prof = rfm.groupby("cluster").agg(customers=("recency", "size"), recency=("recency", "mean"),
                                  frequency=("frequency", "mean"), monetary=("monetary", "mean"),
                                  revenue=("monetary", "sum"))

# rule-based naming of clusters
names, left = {}, set(prof.index)
names[prof.loc[list(left)].frequency.idxmax()] = "Champions"; left -= set(names)           # most orders, biggest spend
names[prof.loc[list(left)].monetary.idxmin()] = "Lapsed Low-Value"; left -= set(names)    # lowest spend, long gone
names[prof.loc[list(left)].recency.idxmax()] = "Slipping Regulars"; left -= set(names)    # good history, not seen lately
for c_ in left:
    names[c_] = "Recent Buyers"                                                           # bought recently, still growing
rfm["segment"] = rfm.cluster.map(names)
seg = rfm.groupby("segment").agg(customers=("recency", "size"), recency_days=("recency", "mean"),
                                 orders_per_customer=("frequency", "mean"),
                                 avg_spend=("monetary", "mean"), revenue=("monetary", "sum"))
seg["customer_share_pct"] = seg.customers / seg.customers.sum() * 100
seg["revenue_share_pct"] = seg.revenue / seg.revenue.sum() * 100
seg = seg.sort_values("revenue_share_pct", ascending=False)
F["rfm_customers"] = int(len(rfm))
F["silhouette"] = {int(k): round(s, 3) for k, s in zip(ks, sil)}
F["segments"] = seg.round(2).reset_index().to_dict("records")
top20 = rfm.monetary.sort_values(ascending=False).head(int(len(rfm) * .2)).sum() / rfm.monetary.sum()
F["top20pct_customers_revenue_share"] = round(top20 * 100, 1)
print(seg.round(1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(list(ks), inertia, marker="o", color=BLUE)
axes[0].axvline(K, ls="--", color=RED)
axes[0].set_title("Elbow Method (choose K)")
axes[0].set_xlabel("K")
axes[0].set_ylabel("Inertia")
axes[1].plot(list(ks), sil, marker="o", color=GREEN)
axes[1].axvline(K, ls="--", color=RED)
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("K")
save(fig, "07_kmeans_k_selection")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
w = .38
xs = np.arange(len(seg))
axes[0].bar(xs - w / 2, seg.customer_share_pct, w, label="% of customers", color=GREY)
axes[0].bar(xs + w / 2, seg.revenue_share_pct, w, label="% of revenue", color=BLUE)
axes[0].set_xticks(xs, seg.index, rotation=20, ha="right")
axes[0].set_title("Customer vs Revenue Share by Segment")
axes[0].legend()
sub = rfm.sample(15000, random_state=RNG)
for s_, col in zip(seg.index, [BLUE, GREEN, ORANGE, RED]):
    m = sub.segment == s_
    axes[1].scatter(np.log1p(sub[m].frequency), np.log1p(sub[m].recency), s=4, alpha=.35, label=s_, color=col)
axes[1].set_xlabel("log(Frequency)")
axes[1].set_ylabel("log(Recency days)")
axes[1].set_title("RFM Clusters")
axes[1].legend(markerscale=3, fontsize=8)
save(fig, "08_rfm_segments")

# %% 6. Revenue forecast (Linear Regression, time-based validation)
m = monthly[["year_month", "revenue"]].copy()
m["t"] = np.arange(len(m))
m["mon"] = m.year_month.dt.month
Xm = pd.concat([m[["t"]], pd.get_dummies(m.mon, prefix="m", drop_first=True).astype(float)], axis=1)
split = len(m) - 6
lr = LinearRegression().fit(Xm.iloc[:split], m.revenue.iloc[:split])
pred_test = lr.predict(Xm.iloc[split:])
mape = mean_absolute_percentage_error(m.revenue.iloc[split:], pred_test)
F["forecast_mape_pct"] = round(mape * 100, 1)

lr_all = LinearRegression().fit(Xm, m.revenue)
fut_t = np.arange(len(m), len(m) + 3)
fut_m = pd.period_range(m.year_month.iloc[-1] + 1, periods=3, freq="M")
Xf = pd.concat([pd.DataFrame({"t": fut_t}),
                pd.get_dummies(pd.Series(fut_m.month), prefix="m").astype(float)
                .reindex(columns=Xm.columns[1:], fill_value=0.0)], axis=1)
fut_pred = lr_all.predict(Xf)
F["forecast_next3_cr"] = {str(p): round(v / CR, 1) for p, v in zip(fut_m, fut_pred)}

fig, ax = plt.subplots(figsize=(10, 4.3))
ax.plot(m.year_month.dt.to_timestamp(), m.revenue / CR, color=BLUE, lw=2, label="Actual")
ax.plot(m.year_month.iloc[split:].dt.to_timestamp(), pred_test / CR, color=ORANGE, lw=2, ls="--",
        label=f"Validation forecast (MAPE {mape*100:.1f}%)")
ax.plot(fut_m.to_timestamp(), fut_pred / CR, color=GREEN, lw=2, ls="--", marker="o", label="Next 3 months")
ax.set_title("Revenue Forecast: Trend + Seasonality (Linear Regression)")
ax.set_ylabel("Revenue (Rs. Crore)")
ax.legend()
save(fig, "09_revenue_forecast")

# %% 7. Order-risk model: will an order be cancelled / returned?
m_df = df[df.order_status != "Shipped"].copy()  # shipped orders have no final outcome yet
cat_cols = ["product_category", "payment_method", "city"]
num_cols = ["unit_price", "quantity", "discount_pct", "total_amount", "hour", "weekday", "month", "is_weekend"]
cut = pd.Timestamp("2025-07-01")                 # time-based split: train on past, test on future
train, test = m_df[m_df.order_datetime < cut], m_df[m_df.order_datetime >= cut]
ytr, yte = train.is_failed.astype(int), test.is_failed.astype(int)
F["model_split"] = {"train_rows": len(train), "test_rows": len(test),
                    "base_failure_rate_pct": round(yte.mean() * 100, 2)}

# baseline: logistic regression
lin = Pipeline([("prep", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                                            ("n", StandardScaler(), num_cols)])),
                ("clf", LogisticRegression(max_iter=300, class_weight="balanced"))])
lin.fit(train[cat_cols + num_cols].sample(400000, random_state=RNG), ytr.loc[train.sample(400000, random_state=RNG).index])
p_lin = lin.predict_proba(test[cat_cols + num_cols])[:, 1]

# main model: gradient boosting
prep = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)],
                         remainder="passthrough")
gb = Pipeline([("prep", prep),
               ("clf", HistGradientBoostingClassifier(max_depth=6, learning_rate=.08, max_iter=200,
                                                      class_weight="balanced", random_state=RNG))])
gb.fit(train[cat_cols + num_cols], ytr)
p_gb = gb.predict_proba(test[cat_cols + num_cols])[:, 1]

thr = np.quantile(p_gb, .80)                     # flag the riskiest 20% of orders
flag = p_gb >= thr
order = np.argsort(-p_gb)
gains = np.cumsum(yte.values[order]) / yte.sum()
top10 = gains[int(len(gains) * .10)]
top20_g = gains[int(len(gains) * .20)]
F["model"] = {
    "logreg_auc": round(roc_auc_score(yte, p_lin), 3),
    "gb_auc": round(roc_auc_score(yte, p_gb), 3),
    "gb_pr_auc": round(average_precision_score(yte, p_gb), 3),
    "flag_top20_precision_pct": round(precision_score(yte, flag) * 100, 1),
    "flag_top20_recall_pct": round(recall_score(yte, flag) * 100, 1),
    "top10pct_orders_capture_failures_pct": round(top10 * 100, 1),
    "top20pct_orders_capture_failures_pct": round(top20_g * 100, 1),
    "lift_top20": round(precision_score(yte, flag) / yte.mean(), 2),
}
# feature importance (permutation, on a sample of the test set)
samp = test.sample(40000, random_state=RNG)
pi = permutation_importance(gb, samp[cat_cols + num_cols], samp.is_failed.astype(int),
                            scoring="roc_auc", n_repeats=3, random_state=RNG, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=cat_cols + num_cols).sort_values()
F["feature_importance"] = imp.sort_values(ascending=False).round(4).to_dict()

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for p_, lab, col in [(p_lin, f"Logistic Reg (AUC {F['model']['logreg_auc']})", GREY),
                     (p_gb, f"Gradient Boosting (AUC {F['model']['gb_auc']})", BLUE)]:
    fpr, tpr, _ = roc_curve(yte, p_)
    axes[0].plot(fpr, tpr, label=lab, color=col, lw=2)
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_title("ROC Curve (Future Test Period)")
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].legend(fontsize=8)
axes[1].barh(imp.index, imp.values, color=BLUE)
axes[1].set_title("What Drives Cancel/Return Risk?")
axes[1].set_xlabel("Drop in AUC when shuffled")
pct = np.arange(1, len(gains) + 1) / len(gains)
axes[2].plot(pct * 100, gains * 100, color=BLUE, lw=2, label="Model")
axes[2].plot([0, 100], [0, 100], "k--", lw=1, label="Random")
axes[2].set_title("Cumulative Gains Chart")
axes[2].set_xlabel("% of orders reviewed (riskiest first)")
axes[2].set_ylabel("% of failures caught")
axes[2].legend()
save(fig, "10_order_risk_model")

# money at stake: avg value of failed orders in flagged top 20%
test = test.assign(risk=p_gb)
flagged_failed_value = test.loc[(test.risk >= thr) & test.is_failed, "total_amount"].sum()
F["model"]["failed_value_in_flagged_cr"] = round(flagged_failed_value / CR, 1)
F["model"]["failed_value_total_test_cr"] = round(test.loc[test.is_failed, "total_amount"].sum() / CR, 1)

# %% 7b. What-if sizing for recommendations
cod = df[df.payment_method == "Cash on Delivery"]
prepaid = df[~df.payment_method.isin(["Cash on Delivery", "Unknown"])]
cod_rate = (cod.order_status == "Cancelled").mean()
pre_rate = (prepaid.order_status == "Cancelled").mean()
cod_cancel_val = cod.loc[cod.order_status == "Cancelled", "total_amount"].sum()
fash_ret_val = df.loc[(df.product_category == "Fashion") & (df.order_status == "Returned"), "total_amount"].sum()
F["whatif"] = {
    "cod_cancel_rate_pct": round(cod_rate * 100, 2),
    "prepaid_cancel_rate_pct": round(pre_rate * 100, 2),
    "cod_cancelled_value_cr": round(cod_cancel_val / CR, 1),
    "saving_if_cod_matches_prepaid_cr": round(cod_cancel_val * (1 - pre_rate / cod_rate) / CR, 1),
    "fashion_returned_value_cr": round(fash_ret_val / CR, 1),
    "saving_if_fashion_returns_fall_25pct_cr": round(fash_ret_val * .25 / CR, 1),
    "tier2_vs_metro_rating_gap": round(
        df[df.city.isin(["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad"])].customer_rating.mean()
        - df[df.city.isin(["Pune", "Kolkata", "Ahmedabad", "Coimbatore", "Jaipur", "Lucknow", "Kochi"])].customer_rating.mean(), 2),
    "electronics_order_share_pct": round((df.product_category == "Electronics").mean() * 100, 1),
}
print(F["whatif"])

# %% 8. Save outputs
monthly.assign(year_month=monthly.year_month.astype(str)).round(2).to_csv("outputs/monthly_kpis.csv", index=False)
seg.round(2).to_csv("outputs/rfm_segment_summary.csv")
cat.round(2).to_csv("outputs/category_summary.csv")
city.round(2).to_csv("outputs/city_summary.csv")
pay.round(2).to_csv("outputs/payment_summary.csv")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


with open("outputs/findings.json", "w") as fh:
    json.dump(clean(F), fh, indent=2)
print(json.dumps(clean({k: F[k] for k in ["yoy_growth_pct", "festive_share_pct", "festive_vs_avg_month_pct",
                                         "peak_hours", "weekend_order_lift_pct", "forecast_mape_pct",
                                         "forecast_next3_cr", "model", "top20pct_customers_revenue_share",
                                         "rating_corr_delivery"]}), indent=2))
print("Done. Charts in charts/, summaries in outputs/")


# %% 9. Overall dashboard (all-in-one view)
fig = plt.figure(figsize=(18, 20), facecolor="white")
gs = fig.add_gridspec(5, 6, height_ratios=[.8, 2.3, 2.3, 2.3, 2.1], hspace=.5, wspace=.6,
                      left=.06, right=.97, top=.92, bottom=.04)
fig.suptitle("E-Commerce Sales Dashboard  |  2M orders, Jan 2023 - Dec 2025 (synthetic data)",
             fontsize=21, fontweight="bold", y=.975)

# --- row 0: KPI cards ---
k = F["kpi"]
cards = [("Orders", f"{k['orders'] / 1e6:.1f} M", BLUE),
         ("Realised revenue", f"Rs. {k['realised_revenue_cr']:,.0f} Cr", GREEN),
         ("Avg order value", f"Rs. {k['avg_order_value']:,.0f}", BLUE),
         ("Cancel rate", f"{k['cancel_rate_pct']}%", ORANGE),
         ("Return rate", f"{k['return_rate_pct']}%", RED),
         ("Revenue leakage", f"Rs. {k['revenue_lost_cancel_cr'] + k['revenue_lost_return_cr']:,.0f} Cr", RED)]
for i, (lab, val, col) in enumerate(cards):
    ax = fig.add_subplot(gs[0, i])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#f1f5f9", edgecolor=col, lw=2.5))
    ax.text(.5, .62, val, ha="center", va="center", fontsize=19, fontweight="bold", color=col, transform=ax.transAxes)
    ax.text(.5, .22, lab, ha="center", va="center", fontsize=12, color=GREY, transform=ax.transAxes)

# --- row 1: monthly trend + forecast ---
ax = fig.add_subplot(gs[1, :])
xt = monthly.year_month.dt.to_timestamp()
ax.plot(xt, monthly.revenue / CR, color=BLUE, lw=2.4, label="Actual")
ax.fill_between(xt, monthly.revenue / CR, alpha=.12, color=BLUE)
ax.plot([xt.iloc[-1]] + list(fut_m.to_timestamp()), [monthly.revenue.iloc[-1] / CR] + list(fut_pred / CR),
        color=GREEN, ls="--", marker="o", lw=2, label="Forecast (next 3 months)")
ax.set_title(f"Monthly Realised Revenue (Rs. Cr): festive peak in Oct-Nov, forecast error {F['forecast_mape_pct']}%")
ax.legend(loc="upper left")

# --- row 2: category, category failures, payment ---
ax = fig.add_subplot(gs[2, 0:2])
c_ = cat.sort_values("revenue")
ax.barh(c_.index, c_.revenue / CR, color=BLUE)
for i, v in enumerate(c_.share_pct):
    ax.text(c_.revenue.iloc[i] / CR, i, f"  {v:.0f}%", va="center", fontsize=9)
ax.set_title("Revenue by Category (Rs. Cr)")

ax = fig.add_subplot(gs[2, 2:4])
xs_ = np.arange(len(cat))
ax.bar(xs_ - .2, cat.cancel, .4, label="Cancel %", color=ORANGE)
ax.bar(xs_ + .2, cat.ret, .4, label="Return %", color=RED)
ax.set_xticks(xs_, cat.index, rotation=40, ha="right")
ax.set_title("Cancel & Return Rate by Category")
ax.legend()

ax = fig.add_subplot(gs[2, 4:6])
pc_ = pay.drop("Unknown", errors="ignore").sort_values("cancel", ascending=False)
ax.bar(pc_.index, pc_.cancel, color=[RED if i == "Cash on Delivery" else GREY for i in pc_.index])
ax.set_xticks(range(len(pc_)), pc_.index, rotation=40, ha="right")
ax.set_title("Cancellation Rate by Payment (%)")

# --- row 3: city, order-time heatmap, segments ---
ax = fig.add_subplot(gs[3, 0:2])
cc_ = city.drop("Unknown", errors="ignore").sort_values("revenue", ascending=False)
ax.bar(cc_.index, cc_.revenue / CR, color=GREEN)
ax.set_xticks(range(len(cc_)), cc_.index, rotation=40, ha="right")
ax.set_title("Revenue by City (Rs. Cr)")

ax = fig.add_subplot(gs[3, 2:4])
ax.imshow(heat.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(0, 24, 3), range(0, 24, 3))
ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.grid(False)
ax.set_xlabel("Hour of day")
ax.set_title("Order Volume: Hour x Weekday")

ax = fig.add_subplot(gs[3, 4:6])
ys_ = np.arange(len(seg))
ax.barh(ys_ + .2, seg.customer_share_pct, .4, label="% customers", color=GREY)
ax.barh(ys_ - .2, seg.revenue_share_pct, .4, label="% revenue", color=BLUE)
ax.set_yticks(ys_, seg.index)
ax.invert_yaxis()
ax.set_title("Customer Segments (RFM + KMeans)")
ax.legend(loc="lower right")

# --- row 4: model gains, drivers, recommendations ---
ax = fig.add_subplot(gs[4, 0:2])
ax.plot(pct * 100, gains * 100, color=BLUE, lw=2, label="Model")
ax.plot([0, 100], [0, 100], "k--", lw=1, label="Random")
ax.set_title(f"Order-Risk Model: Gains (AUC {F['model']['gb_auc']})")
ax.set_xlabel("% of orders reviewed (riskiest first)")
ax.set_ylabel("% of failures caught")
ax.legend()

ax = fig.add_subplot(gs[4, 2:4])
ax.barh(imp.index, imp.values, color=BLUE)
ax.set_title("What Drives Cancel / Return Risk?")
ax.set_xlabel("Drop in AUC when shuffled")

ax = fig.add_subplot(gs[4, 4:6])
ax.axis("off")
w_ = F["whatif"]
ch, sr = seg.loc["Champions"], seg.loc["Slipping Regulars"]
rec = (f"Recommendations\n\n"
       f"1. Move COD buyers to prepaid\n    saves about Rs. {w_['saving_if_cod_matches_prepaid_cr']} Cr\n"
       f"2. Cut Fashion returns by 25%\n    saves about Rs. {w_['saving_if_fashion_returns_fall_25pct_cr']} Cr\n"
       f"3. Win back Slipping Regulars\n    {sr.revenue_share_pct:.0f}% of revenue, ~{sr.recency_days:.0f} days idle\n"
       f"4. Protect Champions\n    {ch.customer_share_pct:.0f}% of customers, {ch.revenue_share_pct:.0f}% of revenue\n"
       f"5. Faster tier-2 delivery (5 vs 3 days)\n"
       f"6. Stock up for Oct-Nov; promote 7-9 PM")
ax.text(0, 1, rec, va="top", fontsize=11.5, linespacing=1.5, transform=ax.transAxes)

fig.savefig("charts/11_overall_dashboard.png", dpi=110, bbox_inches="tight")
plt.show()
