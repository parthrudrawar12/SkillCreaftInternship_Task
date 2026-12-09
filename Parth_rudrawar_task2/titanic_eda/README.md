# Task 02 – Titanic Data Cleaning & EDA (SkillCraft Technology)

**Dataset (original Kaggle):** https://www.kaggle.com/c/titanic/data → download `train.csv` into the `data/` folder.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Titanic_EDA.ipynb      # or: python titanic_eda.py
```
Charts are saved in `outputs/`, along with `titanic_cleaned.csv`.

## What is covered
1. Load & inspect (shape, dtypes, summary stats)
2. Cleaning: missing values (Age by Title+Pclass median, Embarked mode, Cabin → Has_Cabin + Deck), duplicates, dtypes, IQR outliers
3. Feature engineering: Title, FamilySize, IsAlone, AgeGroup, log(Fare)
4. Univariate, bivariate and multivariate EDA (12 charts)
5. Chi-square tests and key findings

## Structure
```
titanic_eda/
├── Titanic_EDA.ipynb
├── titanic_eda.py
├── requirements.txt
├── data/train.csv   <- add from Kaggle
└── outputs/
```
