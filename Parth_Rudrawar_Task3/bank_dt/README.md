# Task 03 – Decision Tree Classifier (Bank Marketing) – SkillCraft Technology

**Dataset:** Bank Marketing (original UCI; also on Kaggle)
- https://archive.ics.uci.edu/dataset/222/bank+marketing
- https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset

Download the CSV (`bank-full.csv` or `bank.csv`) into the `data/` folder.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Bank_Marketing_Decision_Tree.ipynb     # or: python bank_decision_tree.py
```
Charts are saved to `outputs/`.

## Steps
1. Load, inspect, clean (duplicates, 'unknown' categories, target imbalance)
2. EDA – subscription rate by job, month, poutcome, etc.
3. Preprocessing – one-hot encoding, stratified split, `duration` removed (data leakage)
4. Baseline tree vs tuned tree (GridSearchCV)
5. Metrics – accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve
6. Tree plot, text rules, feature importance
7. Comparison with/without `duration`, conclusions
