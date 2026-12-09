# Task 03 - Decision Tree on Bank Marketing (run: python bank_decision_tree.py)
import matplotlib
matplotlib.use('Agg')

# # Task 03 – Decision Tree Classifier: Will a Customer Subscribe?
# **SkillCraft Technology – Data Science / Data Analytics**
# 
# Dataset: **Bank Marketing** (UCI Machine Learning Repository, also on Kaggle)
# - UCI: https://archive.ics.uci.edu/dataset/222/bank+marketing
# - Kaggle: https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset
# 
# **Goal:** predict whether a customer will purchase the product (subscribe to a term deposit, `y = yes/no`) from demographic and behavioural data using a Decision Tree.

import warnings; warnings.filterwarnings("ignore")
import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)

sns.set_theme(style="whitegrid", palette="deep")
RANDOM_STATE = 42
os.makedirs("outputs", exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.close('all')

# ## 1. Load the data

# Put the original file (bank-full.csv or bank.csv) inside the data/ folder.
files = sorted(glob.glob("data/*.csv"), key=lambda f: "full" not in f)   # prefer bank-full.csv
assert files, "No CSV found in data/ - download the dataset first (see README)."
DATA_PATH = files[0]
df = pd.read_csv(DATA_PATH, sep=None, engine="python")    # auto-detects ';' or ','
df.columns = df.columns.str.strip().str.replace('"', "")
# some Kaggle copies name the target 'deposit' instead of 'y'
if "deposit" in df.columns and "y" not in df.columns:
    df = df.rename(columns={"deposit": "y"})
print("File :", DATA_PATH)
print("Shape:", df.shape)
df.head()

# ## 2. Data understanding & cleaning

df.info()

print("Missing values :", df.isnull().sum().sum())
print("Duplicate rows :", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

# 'unknown' is a placeholder category in this dataset (not a NaN) - count it
cat_cols = df.select_dtypes(include="object").columns.drop("y")
print()
print((df[cat_cols] == "unknown").sum()[lambda s: s > 0])

# `unknown` is kept as its own category: it is informative (e.g. `poutcome = unknown` means the customer was never contacted before) and avoids guessing values.

df["y"] = df["y"].str.strip().str.lower()
print(df["y"].value_counts())
print((df["y"].value_counts(normalize=True) * 100).round(2))
plt.figure(figsize=(4.5, 4))
sns.countplot(x="y", data=df); plt.title("Target: subscribed? (imbalanced)")
save("01_target_balance")

# The target is **imbalanced** (≈ 88% 'no'). Accuracy alone is misleading, so we also report precision, recall, F1 and ROC-AUC, and use `class_weight='balanced'`.

# ## 3. Exploratory analysis

num_cols = df.select_dtypes(include="number").columns.tolist()
df[num_cols].hist(bins=30, figsize=(13, 8)); plt.suptitle("Numeric feature distributions")
save("02_numeric_hist")

fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for a, col in zip(ax.ravel(), ["job", "marital", "education", "contact", "month", "poutcome"]):
    if col not in df.columns: a.axis("off"); continue
    rate = df.groupby(col)["y"].apply(lambda s: (s == "yes").mean()).sort_values()
    rate.plot.barh(ax=a); a.set_title(f"Subscription rate by {col}"); a.set_xlabel("rate")
save("03_subscription_rate_by_category")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, col in zip(ax, ["age", "balance", "campaign"]):
    sns.boxplot(x="y", y=col, data=df, ax=a, showfliers=False); a.set_title(f"{col} vs subscription")
save("04_numeric_vs_target")

# ## 4. Preprocessing
# - Target `y` → 1 (yes) / 0 (no)
# - Categorical columns → one-hot encoding
# - **`duration` (last call length) is dropped.** It is only known *after* the call ends, so it leaks the outcome and would not be available when deciding whom to call. (Both versions are compared at the end.)
# - Stratified 80/20 train-test split.

data = df.copy()
data["y"] = (data["y"] == "yes").astype(int)

def prepare(frame, drop_duration=True):
    X = frame.drop(columns=["y"] + (["duration"] if drop_duration and "duration" in frame else []))
    X = pd.get_dummies(X, drop_first=True)
    return X, frame["y"]

X, y = prepare(data, drop_duration=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Features:", X.shape[1], "| train:", X_train.shape, "| test:", X_test.shape)

# ## 5. Baseline decision tree (unrestricted)

def evaluate(model, Xtr, ytr, Xte, yte, label):
    pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
    return {"Model": label,
            "Train acc": accuracy_score(ytr, model.predict(Xtr)),
            "Test acc": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred, zero_division=0),
            "Recall": recall_score(yte, pred),
            "F1": f1_score(yte, pred),
            "ROC-AUC": roc_auc_score(yte, proba)}

base = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_train, y_train)
results = [evaluate(base, X_train, y_train, X_test, y_test, "Unrestricted tree")]
pd.DataFrame(results).round(3)

# Train accuracy ≈ 100% vs much lower test accuracy shows the unrestricted tree **overfits**. Next we limit its complexity.

# ## 6. Hyper-parameter tuning (GridSearchCV, 5-fold, scoring = ROC-AUC)

grid = {"max_depth": [3, 4, 5, 6, 8, 10],
        "min_samples_leaf": [20, 50, 100],
        "criterion": ["gini", "entropy"],
        "class_weight": [None, "balanced"]}
gs = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE), grid,
                  scoring="roc_auc", cv=5, n_jobs=-1)
gs.fit(X_train, y_train)
print("Best params :", gs.best_params_)
print("Best CV AUC : {:.3f}".format(gs.best_score_))
best = gs.best_estimator_

# ## 7. Evaluation on the test set

results.append(evaluate(best, X_train, y_train, X_test, y_test, "Tuned tree"))
pd.DataFrame(results).round(3)

y_pred = best.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))
print("5-fold CV accuracy: {:.3f}".format(cross_val_score(best, X, y, cv=5).mean()))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=["No", "Yes"]).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Confusion matrix (test)")
RocCurveDisplay.from_estimator(best, X_test, y_test, ax=ax[1]); ax[1].plot([0, 1], [0, 1], "k--", alpha=.5)
ax[1].set_title("ROC curve (test)")
save("05_confusion_matrix_roc")

# ## 8. Visualising and interpreting the tree

plt.figure(figsize=(22, 10))
plot_tree(best, max_depth=3, feature_names=X.columns, class_names=["No", "Yes"],
          filled=True, rounded=True, fontsize=9, proportion=True)
plt.title("Decision tree (top 3 levels)")
save("06_decision_tree")

print(export_text(best, feature_names=list(X.columns), max_depth=3))

imp = pd.Series(best.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
plt.figure(figsize=(8, 5))
imp[::-1].plot.barh(); plt.title("Top 12 feature importances"); plt.xlabel("importance")
save("07_feature_importance")
imp.round(3)

# ## 9. Effect of the `duration` feature (for comparison only)

Xd, yd = prepare(data, drop_duration=False)
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, stratify=yd, random_state=RANDOM_STATE)
m = DecisionTreeClassifier(random_state=RANDOM_STATE, **gs.best_params_).fit(Xd_tr, yd_tr)
cmp = pd.DataFrame([evaluate(best, X_train, y_train, X_test, y_test, "Without duration (realistic)"),
                    evaluate(m, Xd_tr, yd_tr, Xd_te, yd_te, "With duration (leaky)")])
cmp.round(3)

# ## 10. Conclusions

r = pd.DataFrame(results).set_index("Model")
print(r.round(3).to_string())
print("\nTop predictors:", ", ".join(imp.index[:5]))

# - The tree predicts subscription from demographic and behavioural features only; tuning (depth, leaf size, class weights) removes the overfitting of the unrestricted tree.
# - Because the data is imbalanced, **recall, F1 and ROC-AUC** matter more than accuracy.
# - Typical strong signals in this dataset: outcome of the previous campaign (`poutcome`), month and day of contact, account `balance`, `age`, `housing`/`loan` status and number of contacts (`campaign`, `pdays`).
# - `duration` boosts scores a lot but is not usable in practice (it leaks the result).
# - **Next steps:** try Random Forest / Gradient Boosting, and use probability thresholds to rank customers for the campaign.
# 
# *(Check that the numbers printed on your run match any figures you quote in your report.)*
