"""
Generate a realistic synthetic e-commerce orders dataset (~2 million rows).

Built-in business patterns (so the analysis has real signal to find):
  * Revenue growth over 3 years + festive-season peak (Oct-Nov) + weekend lift
  * Evening / lunch-time ordering peaks
  * Heavy-tailed customer activity (few customers order very often)
  * Cash-on-Delivery and high-value orders cancel more
  * Fashion has the highest return rate
  * Slow delivery -> lower customer rating
  * Deliberate data-quality issues: duplicates, missing values

Usage:  python generate_data.py
Output: data/ecommerce_orders_2M.csv.gz
"""
import os

import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

rng = np.random.default_rng(42)
N = 2_000_000
N_CUSTOMERS = 400_000

# ---------- time: growth trend x festive season x weekend ----------
days = np.arange("2023-01-01", "2026-01-01", dtype="datetime64[D]")
t = np.arange(len(days)) / len(days)
month = days.astype("datetime64[M]").astype(int) % 12 + 1
weekday = (days.astype("datetime64[D]").astype(int) + 3) % 7  # 0=Mon
month_factor = np.select([month == 10, month == 11, month == 12, month == 1],
                         [1.35, 1.55, 1.15, 1.10], default=1.0)
w = (1 + 0.6 * t) * month_factor * np.where(weekday >= 5, 1.18, 1.0)
day_idx = rng.choice(len(days), N, p=w / w.sum())
hour_p = np.array([1, .6, .4, .3, .3, .5, 1, 2, 3, 3.5, 4, 4.5, 5, 4.5, 4, 4, 4.5, 5, 6, 7.5, 8, 7, 4.5, 2.5])
hour = rng.choice(24, N, p=hour_p / hour_p.sum())
order_ts = (days[day_idx].astype("datetime64[s]")
            + (hour * 3600 + rng.integers(0, 3600, N)).astype("timedelta64[s]"))

# ---------- customers (heavy-tailed activity, fixed home city) ----------
cust = (rng.random(N) ** 2.2 * N_CUSTOMERS).astype(int) + 1
cities = ["Chennai", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Kolkata",
          "Pune", "Coimbatore", "Ahmedabad", "Jaipur", "Lucknow", "Kochi"]
states = ["Tamil Nadu", "Maharashtra", "Delhi", "Karnataka", "Telangana", "West Bengal",
          "Maharashtra", "Tamil Nadu", "Gujarat", "Rajasthan", "Uttar Pradesh", "Kerala"]
city_p = np.array([.11, .15, .14, .14, .10, .07, .08, .05, .05, .04, .04, .03])
cust_city = rng.choice(12, N_CUSTOMERS + 1, p=city_p)
city_i = cust_city[cust]

# ---------- products ----------
cat_names = ["Electronics", "Fashion", "Home & Kitchen", "Beauty", "Books", "Sports", "Grocery", "Toys"]
cat_p = [.16, .22, .14, .10, .07, .09, .14, .08]
price_rng = np.array([(2000, 60000), (300, 6000), (250, 12000), (150, 3000),
                      (100, 1200), (300, 9000), (50, 1500), (150, 3500)])
cat_i = rng.choice(8, N, p=cat_p)
unit_price = np.round(np.exp(rng.uniform(np.log(price_rng[cat_i, 0]), np.log(price_rng[cat_i, 1]))), 2)

disc_vals = np.array([0, 5, 10, 15, 20, 30])
discount = rng.choice(disc_vals, N, p=[.35, .15, .2, .12, .1, .08])
# higher discount -> slightly bigger baskets
qty_p = np.array([[.62, .20, .10, .05, .03],
                  [.52, .24, .13, .07, .04]])
qty = np.where(discount >= 15,
               rng.choice([1, 2, 3, 4, 5], N, p=qty_p[1]),
               rng.choice([1, 2, 3, 4, 5], N, p=qty_p[0]))
total = np.round(unit_price * qty * (1 - discount / 100), 2)

pay_names = np.array(["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking", "Wallet"])
pay_i = rng.choice(6, N, p=[.38, .20, .14, .17, .06, .05])
is_cod = pay_i == 3

# ---------- order outcome ----------
p_cancel = 0.03 + 0.07 * is_cod + 0.04 * (total > 25000) + 0.01 * (discount >= 20)
p_return = np.where(cat_i == 1, 0.14, np.where(cat_i == 0, 0.08, 0.04)) + 0.01 * (discount >= 20)
u = rng.random(N)
status = np.where(u < p_cancel, "Cancelled",
          np.where(u < p_cancel + p_return, "Returned",
          np.where(rng.random(N) < 0.03, "Shipped", "Delivered")))

metro = np.isin(city_i, [0, 1, 2, 3, 4])
delivery_days = np.clip(np.round(rng.normal(np.where(metro, 3.0, 5.0), 1.3)), 1, 10)
rating = np.clip(np.round(4.5 - 0.35 * (delivery_days - 3) - 0.8 * (status == "Returned")
                          + rng.normal(0, 0.8, N)), 1, 5)

df = pd.DataFrame({
    "order_id": np.arange(1_000_001, 1_000_001 + N),
    "customer_id": np.char.add("C", np.char.zfill(cust.astype(str), 6)),
    "order_datetime": pd.to_datetime(order_ts).strftime("%Y-%m-%d %H:%M:%S"),
    "product_category": np.array(cat_names)[cat_i],
    "unit_price": unit_price, "quantity": qty, "discount_pct": discount,
    "total_amount": total,
    "payment_method": pay_names[pay_i],
    "city": np.array(cities)[city_i], "state": np.array(states)[city_i],
    "order_status": status,
    "delivery_days": delivery_days,
    "customer_rating": rating,
})

# ---------- deliberate data-quality problems ----------
df.loc[status == "Cancelled", "delivery_days"] = np.nan
df.loc[status == "Cancelled", "customer_rating"] = np.nan
df.loc[rng.random(N) < .12, "customer_rating"] = np.nan
df.loc[rng.random(N) < .01, "city"] = None
df.loc[rng.random(N) < .005, "payment_method"] = None
df = pd.concat([df, df.sample(20_000, random_state=1)]).sample(frac=1, random_state=2).reset_index(drop=True)

df.to_csv("data/ecommerce_orders_2M.csv.gz", index=False)
print(f"Saved {len(df):,} rows -> data/ecommerce_orders_2M.csv.gz")
