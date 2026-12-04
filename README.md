# 🏠 Singapore HDB Resale Price Prediction

## 📊 Project Overview

This project uses historical HDB resale transaction data (January 1990 to September 2020) to build a regression model that predicts resale prices. The goal is to find effective preprocessing techniques and use a simple linear regression model to forecast prices accurately.

---

## 🗂️ Data Loading

- **Source**: Multiple CSV files with the same schema were concatenated.
- **Columns**:
  - *Text-based*: `town`, `flat_type`, `street_name`, `storey_range`, `flat_model`, `remaining_lease`
  - *Numeric*: other fields
- **Dropped Features**: `block`, `street_name` — too specific and not helpful for general trends.

---

## 🧹 Data Preprocessing

| Feature                 | Preprocessing                                                                 | Comments                                                                                           |
|------------------------|--------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------|
| `resale_price`         | Divided by 100,000                                                              | A value of 4.0 means S$400,000                                                           |
| `flat_model`           | Lowercased; tested one‑hot & label encoding                                     | Encoding reduced performance; lowercasing kept                                                    |
| `storey_range`         | Converted to average; binned into Low (<5), Mid (5–9), High (≥10)               | Using min or max storey didn’t improve results                                                    |
| `remaining_lease`      | Converted to months; computed `flat_age` from `lease_commence_date`            | Only present from 2015; missing values are filled with the training mean                                                              |
| `flat_type`            | Removed stray hyphens for cleanliness                                           |                                                                                                    |
| `town`                 | Tested regional grouping (East, North, NE, Central, West)                       | Grouping worsened model performance                                                               |
| `year`, `month`        | Extracted from transaction date; tested cyclic month encoding                   | Did not significantly affect performance                                                          |

---

## 📆 Data Splitting

- Time-aware split: older data used for training, latest (2019–2020) for test.
- Training spans varied (e.g., 1990–2018, 2000–2018, 2010–2018, …).
- Finding: More recent training data leads to better test performance.

---

## 🔄 Model Pipeline

- **Categorical** (one-hot encoded): `flat_model`, `flat_type`, `storey_range_height` (low/mid/high), `region` (this holds the town name, as regional grouping was dropped)
- **Numeric** (mean imputed, then standard scaled): `month`, `floor_area_sqm`, `storey_range_avg`, `remaining_lease_month`, `flat_age`

---

## 🤖 Model & Training

- Model: **Linear Regression** (fast and effective under time constraints)
- Random Forest and XGBoost were considered but not tried, due to limited time and computing resources
- `GridSearchCV` over `fit_intercept` and `positive` (5 folds)

---

## 📈 Performance Summary

| Training Range | Test Range     | R² (Train) | R² (Test) | MAE   | MSE   |
|----------------|----------------|------------|-----------|-------|-------|
| 1990–2018      | 2019–2020      | 0.668      | 0.486     | 0.773 | 1.206 |
| 2000–2018      | 2019–2020      | 0.620      | 0.558     | 0.727 | 1.037 |
| 2010–2018      | 2019–2020      | 0.785      | 0.819     | 0.492 | 0.425 |
| 2015–2018      | 2019–2020      | 0.864      | 0.852     | 0.449 | 0.348 |
| 2017–2018      | 2019–2020      | 0.868      | 0.857     | 0.444 | 0.336 |
| 2018           | 2019–2020      | 0.869      | 0.859     | 0.439 | 0.330 |
| *Baseline, 2018* | 2019–2020    |            | *0.697*   | *0.580* |     |

MAE is in units of S$100,000, so 0.439 is about S$43,900. The baseline predicts the median 2018 price for the same town and flat type.

**Conclusion**: Training on recent data works better than using the whole history. The differences among the last three windows are very small.

**Caveats**
- The training window was compared using the test set, so the best test score is slightly optimistic. A separate validation year would avoid this.
- The model has no feature for the year, so it cannot follow price trends over a long training window.
- Cross-validation folds are not time-ordered, and some grid-search options give unstable folds.

The `1990` to `2015` rows differ slightly from `Reporting.pdf`: the 2015–2016 remaining lease values were previously dropped by a parsing bug.

---

## 🧠 Feature Importance

- **Location (`town`)**: most impactful predictor
  - Premium areas (e.g., Bukit Timah, Marine Parade) have high positive coefficients
  - Peripheral estates (e.g., Sembawang, Choa Chu Kang) have negative impact
- **Flat Model**: certain types (e.g., Terrace, Type S2) significantly increase price
- **Additional Factors**: floor area, remaining lease, flat age and storey also matter
- Coefficients of one-hot and scaled numeric features are not directly comparable, and remaining lease and flat age are closely related, so treat this ranking as indicative

---

## ✅ Conclusion

- Latest data significantly enhances model performance
- **Location** is the strongest determinant of resale price
- Simple models with robust preprocessing can perform well
- Potential extensions:
  - Use more advanced regressors (e.g., RF, XGBoost)
  - Integrate new features (e.g., proximity to amenities)

---

## ▶️ Run It

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Run from the repository root. The notebook overwrites the files in `model/` and `results/`. To reproduce other rows of the table, change the years in the train/test split cell.

The saved model was created with scikit-learn 1.7.2. Only load pickle files you trust.

## 📂 File Structure
```bash
Kaggle_HDB/             # Raw CSV files
main.ipynb              # Preprocessing, training and evaluation
HTML notebook/main.html # HTML copy of the notebook
model/regressor_lr.sav  # Fitted GridSearchCV pipeline (pickle)
results/                # Plots and test predictions
Reporting.pdf           # Original report summary
old code/               # Earlier version, kept for reference
```
