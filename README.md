# Disease Classification Project

## Project title and overview

This project develops a machine learning pipeline for a **health/disease classification task**. The goal is to predict whether a patient has disease (`Has_Disease = 1`) or no disease (`Has_Disease = 0`) using available patient health records such as age, BMI, heart rate, city, cholesterol level, medications, follow-up status, diagnosis code, and notes. The project is organized into three main notebooks: exploratory data analysis, preprocessing, and model training/evaluation.

**Main objective:** build a reproducible classification workflow that performs data exploration, preprocessing, model comparison, hyperparameter tuning, class-imbalance handling, final model selection, and model artifact saving.

---

## Problem statement

The task is to predict the binary target variable:

```text
Has_Disease
```

where:

```text
0 = No Disease
1 = Disease
```

The intended output of the project is:

```text
A fitted classification pipeline that can predict whether an unseen patient record belongs to the disease class or non-disease class.
```

Because the target classes are imbalanced, the project does not rely mainly on accuracy. Instead, it focuses on metrics that better reflect disease-class detection, especially **precision, recall, F1 score, ROC AUC, and PR AUC**.

---

## Methodology

The project follows this workflow:

```text
→ 01_visualization.ipynb
→ 02_preprocessing.ipynb
→ 03_training.ipynb
→ 04_inference.ipynb
→ saved model artifacts
```

### 1. Exploratory Data Analysis

Notebook:

```text
01_visualization.ipynb
```

Main work completed:

- Loaded the cleaned health records dataset.
- Checked dataset shape, missing values, duplicates, data types, unique values, and descriptive statistics.
- Identified unusable columns.
- Checked duplicate rows before and after excluding identifier-like or unusable columns.
- Studied the disease-class distribution.
- Identified continuous and categorical variables.
- Visualized continuous variables against the target.
- Created a Spearman correlation heatmap for continuous variables and the target.
- Visualized categorical variables against `Has_Disease`.
- Used Cramér’s V to measure categorical association strength with the target.

Intended output:

```text
A clear understanding of data quality, target imbalance, feature types, and weak/strong feature associations before model training.
```

### 2. Data preprocessing

Notebook:

```text
02_preprocessing.ipynb
```

Main preprocessing steps:

- Dropped unusable columns:

```text
Unnamed: 0
Patient_ID
Name
Blood_Pressure
Gender
Diabetic
Smoker
Last_Visit_Date
```

- Removed duplicate rows.
- Defined continuous columns:

```text
Age
BMI
Heart_Rate
```

- Defined categorical columns:

```text
City
Cholesterol_Level
Medications
Follow_Up
Diagnosis_Code
Notes
```

- Converted categorical variables to category type.
- Converted continuous variables to numeric.
- Mapped encoded categorical values into readable labels:

```text
Cholesterol_Level:
0.0  → Low
0.52 → Normal
1.0  → High

Follow_Up:
0.0 → No
1.0 → Yes
```

- Split the dataset into features `X` and target `y`.
- Applied one-hot encoding to categorical variables.
- Used a train-test split with stratification to preserve the target-class distribution.

Intended output:

```text
Training and testing feature matrices ready for machine learning, with categorical variables encoded safely and train-test leakage avoided.
```

### 3. Model training and evaluation

Notebook:

```text
03_training.ipynb
```

Main modeling steps:

- Loaded and cleaned the dataset using the same preprocessing logic.
- Split the data into training and testing sets using stratified sampling.
- Built a preprocessing pipeline using `ColumnTransformer`.
- Used `imblearn.pipeline.Pipeline` so that SMOTE is applied correctly inside cross-validation.
- Compared four models:

```text
Logistic Regression
Random Forest
Gradient Boosting
SVM
```

- Used `RandomizedSearchCV` for hyperparameter tuning.
- Used `StratifiedKFold` cross-validation.
- Used `average_precision` as the tuning metric, which corresponds to PR AUC.
- Evaluated tuned models on the untouched test set.
- Selected the best model based on test PR AUC.
- Saved the selected fitted pipeline as a `.joblib` artifact.

Intended output:

```text
A model-comparison table, a selected model, final test metrics, confusion matrix, and a saved fitted pipeline artifact.
```

---

## Visualizations and interpretations

The EDA notebook includes the required visualizations. The main intended figures and interpretations are:

### 1. Missing-value bar chart

Purpose:

```text
Shows which columns contain missing values and whether any columns are unusable due to excessive missingness.
```

Interpretation:

```text
Blood_Pressure contained missing values across the dataset, so it was treated as unusable in the current cleaned-data workflow.
```

### 2. Disease-class distribution plot

Purpose:

```text
Shows the distribution of Has_Disease = 0 and Has_Disease = 1.
```

Interpretation:

```text
The classes are imbalanced, with more non-disease records than disease records. Therefore, accuracy alone is not suitable for model selection.
```

### 3. Continuous-feature distribution plots

Purpose:

```text
Shows how Age, BMI, and Heart_Rate are distributed and how they relate to the disease target.
```

Interpretation:

```text
The continuous features do not show strong visual separation between disease and non-disease classes, which suggests that model performance may be limited.
```

### 4. Spearman correlation heatmap

Purpose:

```text
Measures monotonic association between continuous variables and Has_Disease.
```

Interpretation:

```text
The correlations between continuous features and the target are weak, suggesting limited predictive strength from continuous variables alone.
```

### 5. Categorical-feature plots and Cramér’s V

Purpose:

```text
Compares categorical variables with the target and quantifies categorical association strength.
```

Interpretation:

```text
Cramér’s V values are small. Notes and City had the highest associations among categorical variables, but their association strength was still weak.
```

---

## Results summary

The final selected model from `03_training.ipynb` is:

```text
Selected model: Logistic Regression
```

The final test performance was:

| Metric                      |  Value |
| --------------------------- | -----: |
| Precision for disease class |   0.26 |
| Recall for disease class    |   0.51 |
| F1-score for disease class  |   0.34 |
| Accuracy                    |   0.51 |
| ROC AUC                     | 0.5147 |
| PR AUC                      | 0.2715 |

The confusion matrix was:

```text
[[719 692]
 [237 244]]
```

Interpretation of the confusion matrix:

| Value | Meaning                                               |
| ----: | ----------------------------------------------------- |
|   719 | Correctly predicted no disease                        |
|   692 | Incorrectly predicted disease for non-disease records |
|   237 | Missed disease records                                |
|   244 | Correctly predicted disease records                   |

The fitted model artifact is saved as:

```text
artifacts/best_pipeline.joblib
```

This saved pipeline contains the preprocessing steps, SMOTE step, and selected classifier.

---

## Interpretation of results

Logistic Regression was selected because it achieved the best PR AUC among the tested tuned models. Since the dataset is imbalanced, PR AUC was used as the primary model-selection metric instead of accuracy.

However, the final performance is weak. The ROC AUC is close to `0.50`, which means the model separates disease and non-disease records only slightly better than random guessing. The PR AUC is also only slightly above the disease-class baseline. This suggests that the available features in the cleaned dataset have limited predictive power for `Has_Disease`.

The model detects approximately half of the disease cases, but it also produces many false positives. Therefore, this model is acceptable as a machine learning pipeline demonstration, but it should not be treated as a reliable clinical prediction system.

Key interpretation:

```text
The pipeline is technically correct and reproducible, but the dataset/features are not strong enough to produce a highly accurate disease classifier.
```

---

## Reproduction instructions

### 1. Create and activate environment

Example using Windows PowerShell:

```bash
python -m venv venv
.\venv\Scripts\activate
```

### 2. Install required packages

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy joblib notebook
```

### 3. Expected project structure

```text
Health_clasification/
│
├── data/
│   └── Clean_Heath_Records.csv
│
├── artifacts/
│   └── best_pipeline.joblib
│
├── notebooks/
│   ├── 01_visualization.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_training.ipynb
│   └── 04_inference.ipynb
│
└── README.md
```

### 4. Run notebooks in order

Run the notebooks in this order:

```text
01_visualization.ipynb
02_preprocessing.ipynb
03_training.ipynb
04_inference.ipynb
```

### 5. Train and save model

The training notebook saves the fitted pipeline to:

```text
D:\ML\Health_clasification\artifacts\best_pipeline.joblib
```

### 6. Load model for inference

Example:

```python
import joblib
import pandas as pd

model_path = r"D:\ML\Health_clasification\artifacts\best_pipeline.joblib"
best_pipeline = joblib.load(model_path)

new_records = pd.DataFrame([
    {
        "Age": 0.25,
        "BMI": 0.3500000000000001,
        "Heart_Rate": 0.4714285714285714,
        "City": 0,
        "Cholesterol_Level": "Normal",
        "Medications": 2,
        "Follow_Up": "Yes",
        "Diagnosis_Code": 0,
        "Notes": "Patient feeling fine 🙂"
    }
])

probability = best_pipeline.predict_proba(new_records)[:, 1]
prediction = best_pipeline.predict(new_records)

print("Disease probability:", probability)
print("Predicted class:", prediction)
```

---

## Assumptions and limitations

### Assumptions

- `Has_Disease` is treated as the binary target variable.
- `Has_Disease = 1` is treated as the positive disease class.
- Accuracy is not used as the main selection metric because the dataset is imbalanced.
- PR AUC is used as the main model-selection metric.
- The saved `.joblib` file is a complete fitted pipeline and can be used directly on raw unseen records that have the same feature columns as the training data.
- SMOTE is applied only inside the training/cross-validation pipeline and not to the test set.

### Limitations

- The final ROC AUC and PR AUC are only slightly above baseline.
- The model has low precision for the disease class.
- Many false positives are produced.
- The current cleaned dataset may have lost useful information because columns such as `Blood_Pressure`, `Gender`, `Diabetic`, `Smoker`, and `Last_Visit_Date` were dropped.
- Some features show weak association with the target in EDA.
- The model should not be used for clinical decision-making.
- Better performance may require returning to the raw dataset and creating a more careful cleaned version that preserves clinically meaningful variables.

---

## Final conclusion

This project successfully builds an end-to-end disease classification machine learning pipeline with EDA, preprocessing, cross-validation, model comparison, tuning, imbalance handling, evaluation, model selection, and artifact saving. The best selected model is Logistic Regression, saved as `artifacts/best_pipeline.joblib`. Although the modeling workflow is valid, the final predictive performance is limited, indicating that stronger feature engineering and better raw-data cleaning are required for a more reliable disease prediction model.
