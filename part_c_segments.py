"""Part C -- Segments, spend model and revenue at risk.

Run:  python part_c_segments.py
Reads : data/clean/subscribers.csv (Part A), outputs/test_scores.csv (Part B)
Writes: outputs/segments.csv, outputs/retention_priority.csv
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)


def title(t):
    """Print a banner so the log reads like a report."""
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


subs = pd.read_csv("data/clean/subscribers.csv")

# =============================================================================== 1. K-means
title("1. K-MEANS: elbow and silhouette for K = 2..8")
CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler().fit(subs[CLUSTER_COLS])          # K-means is distance based -> put features on one scale
Xs = scaler.transform(subs[CLUSTER_COLS])
print(" K   inertia  silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    print(f"{k:>2}  {km.inertia_:>8.1f}  {silhouette_score(Xs, km.labels_):.3f}")

K = 4        # chosen: the elbow flattens after 4, silhouette is almost the same for K=3..6, and four segments are easy to act on
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
subs["segment_id"] = kmeans.labels_

# =============================================================================== 2. profile, name, assign
title("2. SEGMENT PROFILE (label 'churned' is used only to DESCRIBE segments, never to build them)")
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
                                      hours=("hours_watched_per_week", "mean"), recharge=("monthly_recharge_inr", "mean"),
                                      churn_rate=("churned", "mean")).round(2)
# business names: Premium = highest recharge, At-Risk = highest churn; the other two by tenure
premium, at_risk = prof["recharge"].idxmax(), prof["churn_rate"].idxmax()
others = prof.drop(index=[premium, at_risk])
names = {premium: "Premium", at_risk: "At-Risk"}
names[others["tenure"].idxmax()] = "Loyal Mainstream"
names[others["tenure"].idxmin()] = "Budget Value"
prof["segment_name"] = prof.index.map(names)
ACTIONS = {"Premium": "Protect: priority support, early access to HD / sports packs, no discounts needed",
           "At-Risk": "Intervene: auto-renew setup, grace period, loyalty or free add-on offer (see retention policy)",
           "Loyal Mainstream": "Nurture: gentle upsell to HD plan, reward tenure",
           "Budget Value": "Maintain: keep low-cost plans simple, upsell one add-on pack"}
prof["action"] = prof["segment_name"].map(ACTIONS)
print(prof.to_string())
print("NOTE: cluster numbers are only labels with no order; the business names carry the meaning.")
subs["segment_name"] = subs["segment_id"].map(names)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("wrote outputs/segments.csv:", len(subs), "rows")

title("2b. ASSIGN A NEW SUBSCRIBER BY HAND (tenure 4, 15 h/week, INR 520)")
new = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_COLS)
z = (new.values - scaler.mean_) / scaler.scale_            # step 1: standardise with the FITTED scaler
dist = np.sqrt(((kmeans.cluster_centers_ - z) ** 2).sum(axis=1))   # step 2: Euclidean distance to each centroid
nearest = int(dist.argmin())                               # step 3: nearest centroid wins
for c in np.argsort(dist):
    print(f"   cluster {c} ({names[c]}): distance {dist[c]:.3f}")
print("hand-computed nearest:", nearest, names[nearest], "| kmeans.predict says:", int(kmeans.predict(z)[0]),
      "| agree:", nearest == int(kmeans.predict(z)[0]))

# =============================================================================== 3. collinearity + spend model
title("3a. CORRELATION of the four viewing features")
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print(corr.round(3).to_string())
print("pairs with |corr| > 0.9:")
for i, a in enumerate(VIEW):
    for b in VIEW[i + 1:]:
        if abs(corr.loc[a, b]) > 0.9:
            print(f"   {a} - {b}: {corr.loc[a, b]:.3f}")

title("3b. SPEND MODEL (only subscribers who stayed: next_cycle_recharge_inr is known)")
FEATS = ["monthly_recharge_inr", "tenure_months"] + VIEW[:1] + ["hd_hours_per_week", "sports_hours_per_week",
                                                                 "channels_watched", "support_calls_90d"]
stay = subs[subs["churned"] == 0]
Xtr, Xte, ytr, yte = train_test_split(stay[FEATS], stay["next_cycle_recharge_inr"], test_size=0.2, random_state=42)
print("train / test rows:", len(Xtr), "/", len(Xte))
ALPHAS = {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}


def spend_pipe(model):
    """StandardScaler then regressor, so coefficients are comparable and CV never leaks."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


models = {"LinearRegression": spend_pipe(LinearRegression()).fit(Xtr, ytr)}
cvr2 = {"LinearRegression": float(np.mean(
    GridSearchCV(spend_pipe(LinearRegression()), {}, cv=5, scoring="r2").fit(Xtr, ytr).best_score_))}
for name, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    gs = GridSearchCV(spend_pipe(est), ALPHAS, cv=5, scoring="r2").fit(Xtr, ytr)
    models[name], cvr2[name] = gs.best_estimator_, gs.best_score_
    print(f"{name}: best alpha {gs.best_params_['model__alpha']}")
print("\nmodel              CV_R2  test_R2    MAE   RMSE")
for name, m in models.items():
    p = m.predict(Xte)
    print(f"{name:<17}{cvr2[name]:>7.4f}{r2_score(yte, p):>9.4f}{mean_absolute_error(yte, p):>7.2f}"
          f"{np.sqrt(mean_squared_error(yte, p)):>7.2f}")

title("3c. LASSO zeroes out redundant features")
lasso_coef = pd.Series(models["Lasso"].named_steps["model"].coef_, index=FEATS)
print(lasso_coef.round(3).to_string())
print("coefficients exactly zero:", list(lasso_coef[lasso_coef == 0].index))

title("3d. STABILITY of the hours_watched_per_week coefficient across five 80% subsamples")
ci = FEATS.index("hours_watched_per_week")
for label, est in [("LinearRegression", LinearRegression()), ("Ridge(alpha=30)", Ridge(alpha=30))]:
    coefs = []
    for k in range(5):
        Xk = Xtr.sample(frac=0.8, random_state=k)
        coefs.append(spend_pipe(est).fit(Xk, ytr.loc[Xk.index]).named_steps["model"].coef_[ci])
    print(f"{label:<18} coefficients {np.round(coefs, 2)} | population std (ddof=0) = {np.std(coefs):.3f}")

# =============================================================================== 4. revenue at risk
title("4. REVENUE AT RISK for the 480 test subscribers")
scores = pd.read_csv("outputs/test_scores.csv")
test = scores.merge(subs, on="subscriber_id", suffixes=("", "_s"))
ridge = models["Ridge"]
# predict next-cycle recharge for EVERY test subscriber, including those who left
test["predicted_next_recharge_inr"] = ridge.predict(test[FEATS]).round(2)
test["revenue_at_risk_inr"] = (test["churn_probability"] * test["predicted_next_recharge_inr"]).round(2)
top = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)[
    ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print(top.to_string(index=False))
print(f"\nsum of revenue at risk (top 15): INR {top['revenue_at_risk_inr'].sum():,.2f}")
print(f"of the 15, {int(top['churned'].sum())} actually churned (base rate 21%)")
print("NOTE: built from test-set subscribers whose outcome is already known -> illustrates the method, not a forward-looking evaluation.")
