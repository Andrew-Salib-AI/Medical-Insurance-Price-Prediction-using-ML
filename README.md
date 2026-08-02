 🏥 Medical Insurance Price Prediction

A machine learning project that predicts **individual medical insurance charges** based on demographic and lifestyle data, comparing a wide range of regression models and preprocessing techniques.

---

## 📁 Dataset
- `insurance.csv` — contains patient records with features: age, sex, BMI, number of children, smoking status, region, and insurance charges.

---

## 🔄 Project Pipeline

### 1. Data Preprocessing
- Loaded and explored the dataset with shape analysis, null checks, and duplicate removal
- Encoded categorical features using 7 different techniques (see below)
- Scaled features using StandardScaler for model compatibility

### 2. Encoding Techniques Explored
| Technique | Column Applied To |
|---|---|
| Binary Mapping | Sex |
| Label Encoding | Smoker |
| One-Hot Encoding | Region |
| Ordinal Encoding | Region |
| Frequency Encoding | Region |
| Binary Encoding | Smoker |
| Hash Encoding | Region |
| Target Encoding | Region |

### 3. Feature Selection Methods
- **Forward Feature Selection** — sequentially adds the most useful features
- **Backward Elimination** — removes least significant features using p-values (OLS)
- **SelectKBest** — F-test & Mutual Information scoring
- **Variance Threshold** — removes low-variance features

### 4. Models Trained
| Model | Tuning |
|---|---|
| Linear Regression | ✗ |
| Polynomial Regression | ✗ |
| Decision Tree Regressor | ✗ |
| Random Forest Regressor | ✅ GridSearchCV |
| Gradient Boosting Regressor | ✅ GridSearchCV |
| Ridge Regression (L2) | ✗ |
| Lasso Regression (L1) | ✗ |
| Elastic Net | ✗ |

### 5. Evaluation Metrics
- RMSE, MAE, R², Adjusted R²
- Visual comparisons: Actual vs Predicted plots, RMSE & R² bar charts, Training Time comparison

---

## 🏆 Results
- **Random Forest & Gradient Boosting** achieved the best RMSE and R² scores
- Ensemble methods consistently outperformed linear and regularization models
- Best pipeline exported using `dill` for deployment

---

## 🛠️ Tech Stack
`Python` `Pandas` `NumPy` `Scikit-learn` `Statsmodels` `Category Encoders` `Seaborn` `Matplotlib` `Dill`

---

## 📂 File Structure
```
├── insurance.csv
├── medical_insurance_prediction.ipynb
├── rf_v1.pkl
└── README.md
```

---

## 🚀 How to Run
```bash
pip install -r requirements.txt
jupyter notebook medical_insurance_prediction.ipynb
```

---

## 📦 requirements.txt
```
pandas
numpy
scikit-learn
seaborn
matplotlib
statsmodels
category_encoders
dill
xgboost
graphviz
optuna
```
