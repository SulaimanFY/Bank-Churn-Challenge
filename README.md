# Bank Customer Churn Prediction

> ⚠️ **Note:** This project was developed for a **private Kaggle competition**. It is optimized for leaderboard performance, not for real-world deployment or interpretability.

## 🎯 Objective

Predict whether a bank customer will churn (close their account) based on demographic and account information.

**Competition Metric:** F1 Score

## 🏆 Best Model

| Model | CV F1 Score | Kaggle Score | Description |
|-------|-------------|--------------|-------------|
| **VotingClassifier (XGB + LGBM + Stacking)** | **0.6655** | **0.66231** | Best performing ensemble |

### Winning Configuration
```python
VotingClassifier(
    estimators=[
        ("xgb", XGBClassifier(...)),      # Tuned XGBoost
        ("lgbm", LGBMClassifier(...)),    # LightGBM
        ("stacking", StackingClassifier(  # Stacking with XGB+LGBM
            estimators=[("xgb", ...), ("lgbm", ...)],
            final_estimator=LogisticRegression(class_weight="balanced")
        ))
    ],
    voting="soft",
    weights=[1, 1, 2]  # Stacking weighted 2x
)
```
- **Scaler:** MinMaxScaler
- **Feature Selection:** SelectKBest(k="all")
- **Best Model File:** `models/best_big_voting.pkl`

## 📁 Project Structure

```
Bank-Churn-Challenge/
├── notebooks/           # Jupyter notebooks for experimentation
│   ├── bagging.ipynb           # RandomForest tuning
│   ├── boosting.ipynb          # XGBoost, LightGBM, HistGB tuning
│   ├── stacking.ipynb          # Stacking experiments
│   ├── voting.ipynb            # Voting classifier experiments
│   ├── logistic.ipynb          # Logistic Regression baseline
│   ├── big_voting.ipynb        # Final ensemble (best model)
│   ├── big_stacking.ipynb      # Large stacking experiment
│   ├── big_voting_threshold.ipynb  # Threshold optimization
│   └── optimization.ipynb      # Feature engineering + optimization
│
├── models/              # Saved trained models (.pkl)
│   ├── best_big_voting.pkl     # 🏆 Best model (but too heavy to push it on Github)
│   ├── best_big_voting_random.pkl
│   ├── best_boosting.pkl
│   ├── best_stacking.pkl
│   └── ...
│
├── submissions/         # Kaggle submission files
│   ├── submission_big_voting.csv
│   ├── submission_optimization_threshold.csv
│   └── ...
│
├── dataset/             # Competition data
│   ├── train_data.csv   # 143,579 samples
│   └── test_data.csv    # 21,455 samples
│
└── .venv/               # Python virtual environment
```

## 📊 Features

### Original Features (10)
| Feature | Type | Description |
|---------|------|-------------|
| CreditScore | Numeric | Customer's credit score (350-850) |
| Geography | Categorical | Country (France, Germany, Spain) |
| Gender | Categorical | Male/Female |
| Age | Numeric | Customer age (18-92) |
| Tenure | Numeric | Years as customer (0-10) |
| Balance | Numeric | Account balance |
| NumOfProducts | Numeric | Number of products (1-4) |
| HasCrCard | Binary | Has credit card (0/1) |
| IsActiveMember | Binary | Active member (0/1) |
| EstimatedSalary | Numeric | Estimated salary |

### Key Insights from EDA
- **Class Imbalance:** 79% stayed, 21% churned
- **Strong Predictors:** Age, Geography (Germany), Gender (Female), NumOfProducts, IsActiveMember
- **Weak Predictors:** CreditScore, HasCrCard, EstimatedSalary

## 🔬 Approach

1. **Data Validation & Cleaning:** Minimal cleaning (convert HasCrCard/IsActiveMember to int)
2. **EDA:** Analyzed feature distributions and relationships with target
3. **Preprocessing:** OneHotEncoder for categoricals, StandardScaler/MinMaxScaler for numericals
4. **Model Selection:** Tested Bagging, Boosting, Stacking, Voting ensembles
5. **Hyperparameter Tuning:** GridSearchCV with 5-fold CV, F1 scoring
6. **Threshold Optimization:** Tuned decision threshold using precision-recall curve
7. **Random Seed Search:** Tested multiple seeds to find optimal randomness

## 🚀 Quick Start

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Open Jupyter
jupyter notebook notebooks/big_voting.ipynb
```

## 📈 Results Summary

| Approach | Best CV F1 |
|----------|------------|
| Logistic Regression | 0.58 |
| RandomForest (Bagging) | 0.6505 |
| XGBoost (Boosting) | 0.6604 |
| Stacking | 0.6625 |
| **VotingClassifier** | **0.6655** |

## ⚙️ Requirements

See `requirements.txt` for full list. Main dependencies:
- Python 3.12+
- scikit-learn
- xgboost
- lightgbm
- pandas, numpy
- matplotlib, seaborn
- jupyter

## 📝 License

This project is for educational and competition purposes only.

---

*Kaggle Competition - Bank Customer Churn Prediction*

