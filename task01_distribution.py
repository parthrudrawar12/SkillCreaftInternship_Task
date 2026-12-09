"""
SkillCraft Technology - Data Science - Task 01
Bar chart / histogram: distribution of Age (continuous) and Gender (categorical)

Dataset : Kaggle - Titanic: Machine Learning from Disaster (train.csv)
Link    : https://www.kaggle.com/c/titanic/data
Author  : Parth Rudrawar
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = os.path.join("data", "train.csv")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        sys.exit(
            f"Dataset not found at '{path}'.\n"
            "Download train.csv from https://www.kaggle.com/c/titanic/data "
            "and place it inside the data/ folder."
        )
    return pd.read_csv(path)


def save(fig_name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, fig_name), dpi=150)
    plt.show()
    plt.close()


def main():
    df = load_data()
    print("Shape:", df.shape)
    print(df[["Age", "Sex"]].describe(include="all"), "\n")
    print("Missing values:\n", df[["Age", "Sex"]].isna().sum(), "\n")

    # Cleaning: Age has missing values -> drop only for age plots
    age = df["Age"].dropna()

    # 1) Histogram - continuous variable (Age)
    plt.figure(figsize=(9, 5))
    plt.hist(age, bins=20, color="#4C9BE8", edgecolor="black")
    plt.axvline(age.mean(), color="red", linestyle="--", label=f"Mean = {age.mean():.1f}")
    plt.axvline(age.median(), color="green", linestyle="--", label=f"Median = {age.median():.1f}")
    plt.title("Distribution of Passenger Age")
    plt.xlabel("Age (years)")
    plt.ylabel("Number of passengers")
    plt.legend()
    save("01_age_histogram.png")

    # 2) Bar chart - categorical variable (Gender)
    counts = df["Sex"].str.title().value_counts()
    plt.figure(figsize=(6, 5))
    ax = sns.barplot(x=counts.index, y=counts.values)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{v} ({v / counts.sum() * 100:.1f}%)", ha="center", fontweight="bold")
    plt.title("Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Number of passengers")
    save("02_gender_bar_chart.png")

    # 3) Age distribution by gender (histogram)
    plt.figure(figsize=(9, 5))
    sns.histplot(data=df.dropna(subset=["Age"]), x="Age", hue="Sex", bins=20,
                 multiple="stack", edgecolor="black")
    plt.title("Age Distribution by Gender")
    plt.xlabel("Age (years)")
    plt.ylabel("Number of passengers")
    save("03_age_by_gender.png")

    # 4) Age groups (binned) - bar chart
    bins = [0, 12, 19, 35, 60, 100]
    labels = ["Child (0-12)", "Teen (13-19)", "Young Adult (20-35)", "Adult (36-60)", "Senior (60+)"]
    groups = pd.cut(age, bins=bins, labels=labels).value_counts().reindex(labels)
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x=groups.index, y=groups.values)
    for i, v in enumerate(groups.values):
        ax.text(i, v + 3, str(v), ha="center", fontweight="bold")
    plt.title("Passengers by Age Group")
    plt.xlabel("Age group")
    plt.ylabel("Number of passengers")
    plt.xticks(rotation=15)
    save("04_age_group_bar_chart.png")

    # 5) Box plot of age by gender
    plt.figure(figsize=(6, 5))
    sns.boxplot(data=df.dropna(subset=["Age"]), x="Sex", y="Age")
    plt.title("Age Spread by Gender")
    save("05_age_boxplot_by_gender.png")

    print("Done. Charts saved in the 'outputs' folder.")


if __name__ == "__main__":
    main()
