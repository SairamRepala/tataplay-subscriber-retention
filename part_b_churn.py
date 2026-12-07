"""Part B -- Churn prediction you can trust.

Run:  python part_b_churn.py
Reads : data/clean/subscribers.csv, data/clean/recharges.csv   (Part A)
Writes: outputs/churn_model.joblib, outputs/test_scores.csv

Order in which the three data sets are used (nothing ever looks at TEST before the very end):
  1. TRAIN      -> fit imputers, scaler, encoder, every model, and the cross-validation grids
  2. VALIDATION -> compare models, draw overfitting curves, pick the alert threshold by cost
  3. TEST       -> used exactly once, at the end, to report the final numbers of the chosen threshold
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, LEAKY, NUMERIC, TARGET, build_model_table, make_preprocessor

COST_MISS, COST_OFFER = 1200, 300        # INR: missed churner vs needless retention offer


def title(t):
    """Print a banner so the log reads like a report."""
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def pipe(model):
    """Preprocessor + model in one Pipeline, so the preprocessor is always fitted on training rows only."""
    return Pipeline([("pre", make_preprocessor()), ("model", model)])


def churn_scores(y_true, y_pred):
    """Accuracy plus precision / recall / F1 of the churn class (label 1)."""
    return (accuracy_score(y_true, y_pred), precision_score(y_true, y_pred, zero_division=0),
            recall_score(y_true, y_pred), f1_score(y_true, y_pred, zero_division=0))


def cost_of(y_true, y_pred):
    """Business cost = 1200 x missed churners + 300 x needless offers."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COST_MISS * fn + COST_OFFER * fp


# =============================================================================== 1. frame the problem
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = build_model_table(subs, rech)

title("1. FRAMING")
print(f"class balance: {int(df[TARGET].sum())} of {len(df)} churned ({df[TARGET].mean() * 100:.2f}%)")
print("recency_days missing for", int(df["recency_days"].isna().sum()), "subscribers")

# =============================================================================== 2. split + leakage experiment
title("2. SPLIT (60 / 20 / 20) AND LEAKAGE EXPERIMENT")
X, y = df[FEATURES + LEAKY], df[TARGET]
# first hold out the TEST set (20%), then split the remainder 75/25 into TRAIN and VALIDATION
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
for name, yy in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"{name:<11}: {len(yy)} rows, {int(yy.sum())} churners")
ids_test = df.loc[X_test.index, "subscriber_id"]

# leakage experiment: same random forest with and without the two leaky columns (validation set only)
leak_num, leak_cat = NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"]
leaky = Pipeline([("pre", make_preprocessor(leak_num, leak_cat)),
                  ("model", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_train, y_train)
clean = pipe(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train[FEATURES], y_train)
for name, m, cols in [("WITH leakage   ", leaky, FEATURES + LEAKY), ("WITHOUT leakage", clean, FEATURES)]:
    p = m.predict(X_val[cols])
    print(f"{name}: validation accuracy {accuracy_score(y_val, p):.3f}, churn F1 {f1_score(y_val, p):.3f}")

# from here on, the leaky columns are dropped everywhere
X_train, X_val, X_test = X_train[FEATURES], X_val[FEATURES], X_test[FEATURES]

# =============================================================================== 3. preprocessing
title("3. PREPROCESSING (fitted on TRAIN only)")
pre = make_preprocessor().fit(X_train)
Z = pre.transform(X_train)
print("output columns:", Z.shape[1])
print("median age learned by imputer:", pre.named_transformers_["num"].named_steps["imputer"].statistics_[NUMERIC.index("age")])
scaler = pre.named_transformers_["num"].named_steps["scaler"]
print(f"scaler mean tenure (train) {scaler.mean_[0]:.2f} vs full-data mean {df['tenure_months'].mean():.2f}")
Zd = Z.toarray() if hasattr(Z, "toarray") else Z
assert not np.isnan(Zd).any(), "missing values remain after transform!"
print("no missing value remains after the transform: OK")

# =============================================================================== 4. baseline, simple models, overfitting
title("4. BASELINE, SIMPLE MODELS, OVERFITTING (validation)")
base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
bp = base.predict(X_val)
print(f"majority baseline: accuracy {accuracy_score(y_val, bp):.3f}, churn F1 {f1_score(y_val, bp, zero_division=0):.3f}")
lr = pipe(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
print("logistic regression acc/prec/rec/F1: %.3f / %.3f / %.3f / %.3f" % churn_scores(y_val, lr.predict(X_val)))
for name, m in [("unrestricted decision tree", DecisionTreeClassifier(random_state=42)),
                ("default random forest    ", RandomForestClassifier(n_estimators=100, random_state=42))]:
    m = pipe(m).fit(X_train, y_train)
    print(f"{name}: train accuracy {accuracy_score(y_train, m.predict(X_train)):.3f}, "
          f"validation F1 {f1_score(y_val, m.predict(X_val)):.3f}")
print("\ndecision-tree depth sweep:")
print("depth  train_acc  val_F1")
for d in range(1, 11):
    m = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_train, y_train)
    print(f"{d:>5}  {accuracy_score(y_train, m.predict(X_train)):>9.3f}  {f1_score(y_val, m.predict(X_val)):>6.3f}")

# =============================================================================== 5. cross-validated tuning (train only)
title("5. GRID SEARCH (5-fold stratified CV on TRAIN only)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gs_lr = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"model__C": [0.01, 0.1, 1, 10, 100]},
                     scoring="f1", cv=cv).fit(X_train, y_train)
gs_rf = GridSearchCV(pipe(RandomForestClassifier(random_state=42)),
                     {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
                      "model__max_features": [3, 4, 5]}, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
for name, gs in [("logistic regression", gs_lr), ("random forest", gs_rf)]:
    n = len(gs.cv_results_["params"])
    i = gs.best_index_
    print(f"{name}: {n} combinations x 5 folds = {n * 5} fits | best {gs.best_params_} | "
          f"CV F1 {gs.best_score_:.3f} (std {gs.cv_results_['std_test_score'][i]:.3f})")
print("LR mean CV F1 per C:", dict(zip([0.01, 0.1, 1, 10, 100], gs_lr.cv_results_["mean_test_score"].round(3))))

# =============================================================================== 6. cost-based threshold (validation) -> test once
title("6. THRESHOLD BY COST (validation) THEN ONE TEST EVALUATION")
thresholds = np.round(np.arange(0.10, 0.9001, 0.05), 2)
chosen = {}
for name, gs in [("random forest", gs_rf), ("logistic regression", gs_lr)]:
    pv = gs.best_estimator_.predict_proba(X_val)[:, 1]
    costs = [cost_of(y_val, (pv >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmin(costs))])          # cheapest threshold on VALIDATION
    chosen[name] = (best_t, min(costs))
    print(f"{name}: best threshold {best_t:.2f}, validation cost INR {min(costs):,}")
    print("   cost curve:", {float(t): int(c) for t, c in zip(thresholds, costs)})

print(f"\nreference policies on TEST: no action = INR {COST_MISS * int(y_test.sum()):,}; "
      f"offer everybody = INR {COST_OFFER * int((y_test == 0).sum()):,} (only the stayers' offers are wasted)")
test_report = {}
for name, gs in [("random forest", gs_rf), ("logistic regression", gs_lr)]:
    t = chosen[name][0]
    pred = (gs.best_estimator_.predict_proba(X_test)[:, 1] >= t).astype(int)     # TEST used here for the first time
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    _, pr, rc, f1 = churn_scores(y_test, pred)
    test_report[name] = dict(cost=cost_of(y_test, pred), recall=rc, f1=f1)
    print(f"{name} @ {t:.2f}: TN/FP/FN/TP = {tn}/{fp}/{fn}/{tp} | precision {pr:.3f} recall {rc:.3f} F1 {f1:.3f} "
          f"| cost INR {cost_of(y_test, pred):,}")

# model selection uses VALIDATION cost only (never the test result)
selected = min(chosen, key=lambda k: chosen[k][1])
sel_gs, sel_t = (gs_rf if selected == "random forest" else gs_lr), chosen[selected][0]
print(f"\nSELECTED (lowest validation cost): {selected} with threshold {sel_t:.2f}")
r = test_report[selected]
no_action = COST_MISS * int(y_test.sum())
print(f"bars on test -> cost {r['cost']:,} <= {0.6 * no_action:,.0f}: {r['cost'] <= 0.6 * no_action} | "
      f"recall {r['recall']:.3f} >= 0.55: {r['recall'] >= 0.55} | F1 {r['f1']:.3f} >= 0.50: {r['f1'] >= 0.50}")

# =============================================================================== 7. explain, persist, score
title("7. EXPLAIN, PERSIST AND SCORE")
rf_best = gs_rf.best_estimator_
names = rf_best.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
print("top-5 random-forest feature importances:\n", imp.head(5).round(3).to_string())
lr_best = gs_lr.best_estimator_
coef = pd.Series(lr_best.named_steps["model"].coef_[0], index=lr_best.named_steps["pre"].get_feature_names_out())
print("\nlogistic-regression coefficients (standardised features):")
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days", "num__hours_watched_per_week"]:
    print(f"   {f:<32}{coef[f]:+.3f}")

final = clone(sel_gs.best_estimator_).fit(X_train, y_train)      # same params, same training rows -> identical model
joblib.dump(final, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
orig_p = sel_gs.best_estimator_.predict_proba(X_test)[:, 1]
assert np.array_equal(((orig_p >= sel_t).astype(int)), (reloaded.predict_proba(X_test)[:, 1] >= sel_t).astype(int))
print("\nreloaded model reproduces the original test predictions exactly: OK",
      "| max |prob difference| =", float(np.abs(orig_p - reloaded.predict_proba(X_test)[:, 1]).max()))

scores = pd.DataFrame({"subscriber_id": ids_test.values, "churn_probability": reloaded.predict_proba(X_test)[:, 1].round(6),
                       "churned": y_test.values})
scores.to_csv("outputs/test_scores.csv", index=False)
print("wrote outputs/test_scores.csv:", scores.shape)
