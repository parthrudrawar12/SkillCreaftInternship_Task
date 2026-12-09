# Task 02 - Titanic data cleaning & EDA (run: python titanic_eda.py)

# # Task 02 – Data Cleaning & EDA on the Titanic Dataset
# **SkillCraft Technology – Data Science / Data Analytics**
# 
# Dataset: original Kaggle *Titanic – Machine Learning from Disaster* (`train.csv`, 891 rows × 12 columns)
# Link: https://www.kaggle.com/c/titanic/data
# 
# **Goal:** clean the data, explore relationships between variables and identify patterns and trends.

import warnings; warnings.filterwarnings("ignore")
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") if os.environ.get("NO_DISPLAY") else None
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
os.makedirs("outputs", exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.close('all')

# ## 1. Load the data

DATA_PATH = "data/train.csv"   # download from Kaggle and place here
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
df.head()

# ## 2. Initial inspection

df.info()

df.describe(include="all").T

# ## 3. Data cleaning

# ### 3.1 Missing values

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
pd.DataFrame({"missing": missing, "percent": missing_pct})[missing > 0].sort_values("missing", ascending=False)

plt.figure(figsize=(9, 4))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap="viridis")
plt.title("Missing values map (yellow = missing)")
save("01_missing_values")

# **Plan**
# - `Age` (~20% missing) → fill with the **median age of the passenger's Title/Pclass group** (better than one global median).
# - `Embarked` (2 missing) → fill with the **mode**.
# - `Cabin` (~77% missing) → too sparse to impute; keep only a **`Has_Cabin`** flag and the **Deck** letter, then drop `Cabin`.

clean = df.copy()

# Title extracted from Name (Mr, Mrs, Miss, Master, ...)
clean["Title"] = clean["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
title_map = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Rare", "the Countess": "Rare",
             "Capt": "Rare", "Col": "Rare", "Don": "Rare", "Dona": "Rare", "Dr": "Rare",
             "Jonkheer": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare"}
clean["Title"] = clean["Title"].replace(title_map)

# Age: median by Title + Pclass
clean["Age"] = clean["Age"].fillna(clean.groupby(["Title", "Pclass"])["Age"].transform("median"))
clean["Age"] = clean["Age"].fillna(clean["Age"].median())

# Embarked: mode
clean["Embarked"] = clean["Embarked"].fillna(clean["Embarked"].mode()[0])

# Cabin -> flag + deck
clean["Has_Cabin"] = clean["Cabin"].notnull().astype(int)
clean["Deck"] = clean["Cabin"].str[0].fillna("Unknown")
clean = clean.drop(columns=["Cabin"])

print("Missing values left:", clean.isnull().sum().sum())

# ### 3.2 Duplicates and data types

print("Duplicate rows:", clean.duplicated().sum())
print("Duplicate PassengerId:", clean["PassengerId"].duplicated().sum())

for c in ["Survived", "Pclass", "Sex", "Embarked", "Title", "Deck"]:
    clean[c] = clean[c].astype("category")
clean["Embarked"] = clean["Embarked"].cat.rename_categories({"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"})
clean.dtypes

# ### 3.3 Outliers (IQR method)

def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return ((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum()

for c in ["Age", "Fare", "SibSp", "Parch"]:
    print(f"{c:6s} outliers: {iqr_outliers(clean[c])}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(y=clean["Age"], ax=ax[0]); ax[0].set_title("Age")
sns.boxplot(y=clean["Fare"], ax=ax[1]); ax[1].set_title("Fare")
save("02_outliers_boxplots")

# Fare has genuine high-value outliers (first-class suites), which are real data, not errors. They are **kept**, and a `log(Fare)` is used where a skewed scale hurts the plots.

clean["Fare_log"] = np.log1p(clean["Fare"])
clean["FamilySize"] = clean["SibSp"] + clean["Parch"] + 1
clean["IsAlone"] = (clean["FamilySize"] == 1).astype(int)
clean["AgeGroup"] = pd.cut(clean["Age"], [0, 12, 18, 35, 60, 100],
                           labels=["Child", "Teen", "Young Adult", "Adult", "Senior"])
clean["Survived_int"] = clean["Survived"].astype(int)
clean.to_csv("outputs/titanic_cleaned.csv", index=False)
clean.head()

# ## 4. Univariate analysis

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
clean["Survived"].value_counts().sort_index().plot.bar(ax=ax[0], color=["#d9534f", "#5cb85c"])
ax[0].set_xticklabels(["Died", "Survived"], rotation=0); ax[0].set_title("Survival count")
sns.countplot(x="Pclass", data=clean, ax=ax[1]); ax[1].set_title("Passenger class")
sns.countplot(x="Sex", data=clean, ax=ax[2]); ax[2].set_title("Sex")
save("03_categorical_counts")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(clean["Age"], bins=30, kde=True, ax=ax[0]); ax[0].set_title("Age distribution")
sns.histplot(clean["Fare"], bins=40, kde=True, ax=ax[1]); ax[1].set_title("Fare distribution (right-skewed)")
save("04_age_fare_distribution")

print("Overall survival rate: {:.1%}".format(clean["Survived_int"].mean()))

# ## 5. Bivariate analysis – what influenced survival?

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, col in zip(ax, ["Sex", "Pclass", "Embarked"]):
    sns.barplot(x=col, y="Survived_int", data=clean, ax=a, errorbar=None)
    a.set_ylabel("Survival rate"); a.set_title(f"Survival by {col}")
    a.set_ylim(0, 1)
save("05_survival_by_sex_class_port")

plt.figure(figsize=(7, 4.5))
sns.barplot(x="Pclass", y="Survived_int", hue="Sex", data=clean, errorbar=None)
plt.ylabel("Survival rate"); plt.title("Survival by class and sex")
save("06_survival_class_sex")

clean.pivot_table(values="Survived_int", index="Sex", columns="Pclass", aggfunc="mean").round(3)

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.kdeplot(data=clean, x="Age", hue="Survived", fill=True, common_norm=False, ax=ax[0])
ax[0].set_title("Age density: survived vs died")
sns.barplot(x="AgeGroup", y="Survived_int", data=clean, errorbar=None, ax=ax[1])
ax[1].set_ylabel("Survival rate"); ax[1].set_title("Survival by age group")
save("07_age_vs_survival")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(x="Pclass", y="Fare_log", hue="Survived", data=clean, ax=ax[0])
ax[0].set_title("log(Fare) by class and survival")
sns.barplot(x="FamilySize", y="Survived_int", data=clean, errorbar=None, ax=ax[1])
ax[1].set_ylabel("Survival rate"); ax[1].set_title("Survival by family size")
save("08_fare_familysize")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.barplot(x="Has_Cabin", y="Survived_int", data=clean, errorbar=None, ax=ax[0])
ax[0].set_xticklabels(["No cabin record", "Cabin recorded"]); ax[0].set_ylabel("Survival rate")
ax[0].set_title("Survival by cabin record")
order = clean.groupby("Title")["Survived_int"].mean().sort_values().index
sns.barplot(x="Title", y="Survived_int", data=clean, order=order, errorbar=None, ax=ax[1])
ax[1].set_ylabel("Survival rate"); ax[1].set_title("Survival by title")
save("09_cabin_title")

# ## 6. Multivariate analysis

num = clean[["Survived_int", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "Has_Cabin"]].copy()
num["Pclass"] = num["Pclass"].astype(int)
plt.figure(figsize=(8, 6))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap")
save("10_correlation_heatmap")

sns.pairplot(clean[["Survived", "Age", "Fare_log", "FamilySize"]], hue="Survived", corner=True)
plt.savefig("outputs/11_pairplot.png", dpi=120); plt.close('all')

g = sns.catplot(x="Pclass", y="Survived_int", hue="Sex", col="Embarked",
                data=clean, kind="bar", errorbar=None, height=3.8, aspect=0.9)
g.set_axis_labels("Class", "Survival rate")
g.savefig("outputs/12_class_sex_embarked.png", dpi=150); plt.close('all')

# ## 7. Statistical checks

from scipy.stats import chi2_contingency
for col in ["Sex", "Pclass", "Embarked", "IsAlone"]:
    chi2, p, _, _ = chi2_contingency(pd.crosstab(clean[col], clean["Survived"]))
    print(f"{col:9s} vs Survived: chi2 = {chi2:7.2f}, p = {p:.2e} ->", "significant" if p < 0.05 else "not significant")

# ## 8. Key findings

s = clean.groupby("Sex")["Survived_int"].mean()
c = clean.groupby("Pclass")["Survived_int"].mean()
a = clean.groupby("AgeGroup")["Survived_int"].mean()
al = clean.groupby("IsAlone")["Survived_int"].mean()
print(f"Overall survival rate : {clean['Survived_int'].mean():.1%}")
print(f"Female / Male         : {s['female']:.1%} / {s['male']:.1%}")
print("By class (1/2/3)      : " + " / ".join(f"{c[i]:.1%}" for i in [1, 2, 3]))
print(f"Children / Seniors    : {a['Child']:.1%} / {a['Senior']:.1%}")
print(f"Alone / With family   : {al[1]:.1%} / {al[0]:.1%}")

# **Patterns and trends (typical results on the original `train.csv`)**
# 1. **Sex is the strongest factor** – roughly 74% of women survived vs ~19% of men ("women and children first").
# 2. **Class matters** – survival falls from ~63% (1st) to ~47% (2nd) to ~24% (3rd).
# 3. **Age** – children (≤12) had a clearly higher survival rate; seniors had the lowest.
# 4. **Fare / Cabin** – higher fares and passengers with a recorded cabin survived more (proxy for class and deck location).
# 5. **Family size** – small families (2–4) fared better than solo travellers or very large families.
# 6. **Port** – Cherbourg passengers survived more, mainly because more of them were 1st class.
# 7. Chi-square tests confirm Sex, Pclass and Embarked are significantly associated with survival.
# 
# **Conclusion:** survival was driven by a combination of gender, social class and age, not by chance.
