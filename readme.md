# House Price Prediction

Predicts residential property sale prices (`SalePrice`) on the Kaggle **House Prices – Advanced Regression Techniques** dataset by combining outlier removal, log-target transformation, domain feature engineering, and Gradient Boosting benchmarks (**Gradient Boosting Regressor** vs. **XGBoost**).

## Project Overview

- **Problem Type:** Supervised Regression
- **Target Variable:** `SalePrice` (log-transformed via `np.log1p` during training and inverted via `np.expm1` for dollar-scale evaluation)
- **Key Features & Engineering:**
  - `TotalSF`: Combined basement, first-floor, and second-floor square footage (`TotalBsmtSF + 1stFlrSF + 2ndFlrSF`)
  - `HouseAge`: Age of property at the time of sale (`YrSold - YearBuilt`)
  - `YearsSinceRemod`: Years elapsed since last remodel (`YrSold - YearRemodAdd`)
  - `TotalBath`: Weighted total of full and half bathrooms across all levels
- **Data Cleaning & Preprocessing:**
  - Removed extreme living-area outliers (`GrLivArea > 4000` with low `SalePrice`) to prevent skewed tree splits.
  - Handled missing values using median imputation for numeric features and most-frequent imputation + one-hot encoding (`handle_unknown="ignore"`) for categorical features.

## Project Structure

```text
pynexia_house-price-prediction/
├── .gitignore
├── README.md
├── requirements.txt
├── house_price_prediction.py              # or .ipynb notebook
└── house_price_actual_vs_predicted.png    # Generated evaluation plot