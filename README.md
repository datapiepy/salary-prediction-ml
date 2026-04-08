# Job Salary Prediction

Regression project predicting job salaries based on employee and company attributes using scikit-learn pipelines and XGBoost.

## Dataset

[250k Job Salary Prediction Dataset](https://www.kaggle.com/datasets/rhythmghai/250k-job-salary-prediction-dataset) — 250,000 synthetic records with 10 features.

| Feature | Type | Description |
|---|---|---|
| `experience_years` | int | Years of work experience |
| `education_level` | ordinal | High School → Diploma → Bachelor → Master → PhD |
| `skills_count` | int | Number of skills |
| `company_size` | ordinal | Startup → Small → Medium → Large → Enterprise |
| `remote_work` | ordinal | No → Hybrid → Yes |
| `certifications` | int | Number of certifications |
| `job_title` | nominal | 12 unique job titles |
| `location` | nominal | 10 countries |
| `industry` | nominal | Dropped — near-zero correlation with salary |
| `salary` | int | Target variable (USD) |

## Feature Engineering

- **Ordinal encoding**: `education_level`, `company_size`, `remote_work` — natural order preserved
- **One-Hot Encoding**: `job_title`, `location` — no ordinal relationship
- **Dropped**: `industry` — near-zero correlation with salary confirmed via correlation analysis

## Project Structure

```
Part 1: Basic Modeling
├── 1.1 Data Loading & EDA
├── 1.2 Feature Engineering
├── 1.3 Distribution & Correlation Analysis
├── 1.4 Train / Test Split (80/20)
├── 1.5 Pipeline & Model Training
└── 1.6 Results

Part 2: Model Improvement
├── 2.1 Hyperparameter Tuning (RandomizedSearchCV)
├── 2.2 Feature Importance
└── 2.3 Final Results
```

## Results

### Part 1 — Model Comparison

| Model | CV R² mean | CV R² std | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| XGBoost | 0.9591 | 0.0006 | 0.9590 | 5544.96 | 7551.47 |
| LinearRegression | 0.9543 | 0.0003 | 0.9541 | 6154.20 | 7987.10 |
| Ridge | 0.9543 | 0.0003 | 0.9541 | 6154.20 | 7987.10 |
| Lasso | 0.9543 | 0.0003 | 0.9541 | 6154.20 | 7987.10 |
| ElasticNet | 0.9457 | 0.0006 | 0.9455 | 6642.50 | 8701.70 |

### Part 2 — Tuned XGBoost vs Baseline

| Model | CV R² mean | CV R² std | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| XGBoost Tuned | 0.9804 | 0.0001 | 0.9806 | 4138.44 | 5197.91 |
| XGBoost | 0.9591 | 0.0006 | 0.9590 | 5544.96 | 7551.47 |

Hyperparameter tuning improved R² from **0.959 → 0.980** and reduced MAE by ~1400 USD.

### Best Model Parameters (XGBoost Tuned)

```
n_estimators=500, learning_rate=0.1, max_depth=6,
colsample_bytree=0.5, subsample=0.8, reg_lambda=~1.0
```

### Top Features by Importance

1. `location_India` — strong negative salary signal
2. `job_title_Business Analyst` — below-average salary
3. `job_title_Data Analyst` — below-average salary
4. `location_USA` — strong positive salary signal
5. `company_size` — larger company correlates with higher salary
6. `experience_years` — expected positive impact

## Setup

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost kagglehub scipy
```

```python
jupyter notebook salary.ipynb
```