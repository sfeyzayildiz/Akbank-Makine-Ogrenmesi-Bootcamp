# Income Classification on the UCI Adult Data (Akbank ML Bootcamp)

My first machine learning project (2025), built during the Akbank Machine Learning Bootcamp (Global AI Hub). It predicts whether a person earns more than $50K a year from census attributes and compares eight classifiers.

## Data

- [Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income) (UCI Adult, via Kaggle): 32,561 rows, 15 columns.
- Missing values are written as `?`. They were converted to missing values and those rows were dropped (32,561 → 30,162 rows).
- The target is imbalanced, about 3 to 1 (≤50K vs >50K), so F1 and ROC AUC are reported next to accuracy.

## Steps

1. Data checks: types, missing values, distributions.
2. Preprocessing: `native_country`, `fnlwgt`, `education` and `race` dropped; categorical columns label-encoded.
3. Model comparison: 8 classifiers, 5-fold cross-validated accuracy on a 75% training split.
4. XGBoost tuning: grid search over `n_estimators` (100, 150, 200), `learning_rate` (0.1, 0.2) and `max_depth` (3, 4, 5), 3-fold CV, scored by accuracy.
5. Evaluation: accuracy, F1, ROC AUC, classification report, confusion matrix and a t-SNE plot.

## Results

5-fold cross-validated accuracy on the training split:

| Model | CV accuracy |
|---|---|
| XGBoost | 0.866 |
| Gradient Boosting | 0.859 |
| Random Forest | 0.845 |
| AdaBoost | 0.844 |
| KNN | 0.839 |
| Logistic Regression | 0.817 |
| Decision Tree | 0.811 |
| SVM | 0.798 |

Tuned XGBoost (`learning_rate` 0.2, `max_depth` 4, `n_estimators` 150) on the held-out 25%:

| Accuracy | F1 (>50K) | ROC AUC |
|---|---|---|
| 0.875 | 0.733 | 0.933 |

Recall for the >50K class is 0.68: the model misses about a third of the higher-income people.

## Limits

- **The test numbers are optimistic.** The split was chosen as the best F1 out of 100 random splits (`random_state` 1–100), so the test set was used for selection. The cross-validated accuracies above do not have this problem.
- The grid search optimises accuracy, not F1.
- Label encoding gives categorical columns an order they do not have.

## Run it

The notebook was run with Python 3.12. Download `adult.csv` from the Kaggle link above, change the path in the first code cell of `mlproject.ipynb`, and install:

```sh
pip install pandas numpy scikit-learn xgboost matplotlib seaborn missingno
```

## Links

- My Kaggle notebook: [ml-project-xgboost](https://www.kaggle.com/code/feyzayildizz/ml-project-xgboost) (`mlproject.ipynb` here is the latest version)
- Notebooks I studied on the same data: [1](https://www.kaggle.com/code/eliamelfior2/classifica-o-com-machine-learning) · [2](https://www.kaggle.com/code/bhupendrarajput/complete-eda-and-machine-learning) · [3](https://www.kaggle.com/code/h31415926f/various-traditional-machine-learning-methods)
