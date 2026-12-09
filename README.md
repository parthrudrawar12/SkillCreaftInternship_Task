# SkillCraft Technology – Data Science Internship – Task 01

**Task:** Create a bar chart or histogram to visualize the distribution of a categorical or continuous variable, such as the distribution of ages or genders in a population.

## Dataset (original Kaggle)
**Titanic – Machine Learning from Disaster** → https://www.kaggle.com/c/titanic/data  
Download `train.csv` and place it in the `data/` folder.

Variables used: `Age` (continuous), `Sex` (categorical)

## Visualizations
| File | Chart |
|------|-------|
| `01_age_histogram.png` | Histogram of Age with mean & median |
| `02_gender_bar_chart.png` | Bar chart of Gender counts and % |
| `03_age_by_gender.png` | Stacked histogram of Age by Gender |
| `04_age_group_bar_chart.png` | Bar chart of Age groups |
| `05_age_boxplot_by_gender.png` | Box plot of Age by Gender |

## How to run
```bash
pip install -r requirements.txt
# put train.csv inside data/
python task01_distribution.py
# or open Parth_Rudrawar_Task01.ipynb in Jupyter
```
Charts are saved in `outputs/`.

## Tools
Python, Pandas, Matplotlib, Seaborn, Jupyter Notebook

## Author
Parth Rudrawar – [LinkedIn](https://www.linkedin.com/in/parth-rudrawar-4ba046360) | [GitHub](https://github.com/parthrudrawar)
