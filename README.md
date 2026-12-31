# pm25-forecasting-samia
group member: 
lagder samia 
Khoukhi feriel
Khecha Sarah
group 2


# PM2.5 Forecasting Using Machine Learning

## Project Overview

This project focuses on forecasting daily surface concentrations of fine particulate matter (PM2.5) using machine learning techniques.

PM2.5 refers to fine particles with a diameter of 2.5 micrometers or less. These particles are an important indicator of air quality and can have significant effects on human health and the environment.

The main objective is to develop and evaluate a machine learning regression model capable of predicting PM2.5 concentrations using historical measurements, meteorological variables, and other available environmental features.

## Research Objective

The project aims to answer the following question:

**To what extent can machine learning models predict daily PM2.5 concentrations, and how does their performance change under different validation strategies and training-data sizes?**

The project investigates:
- The relationship between PM2.5 and environmental variables.
- The impact of temporal and spatial validation strategies.
- The effect of increasing the amount of training data.
- The model's ability to generalize to future unseen observations.

## Dataset Description

The project uses a prepared dataset containing daily air-quality and meteorological observations.

The dataset includes:
- PM2.5 concentration (prediction target).
- Meteorological variables, including temperature, pressure, and wind components.
- Atmospheric variables, including NO2, CO, O3, and Aerosol Optical Depth (AOD).
- Geographic information, including latitude and longitude.
- Historical PM2.5 values and engineered temporal features.

The processed dataset contains **40,393 observations and 39 columns**.

The observations cover the period from **November 25, 2016, to April 6, 2026**.

The target variable is PM2.5 concentration, expressed in µg/m³.

## Methodology

The project follows several stages:

### 1. Data Preparation

The dataset is loaded and prepared for machine learning.

This stage includes:
- Data inspection and exploratory analysis.
- Missing-value handling.
- Data cleaning and preprocessing.
- Feature selection.
- Feature engineering, including lag features, rolling statistics, and temporal features.

### 2. Feature Engineering

Additional features are created to capture temporal patterns and relationships in the data, including:

- Lagged PM2.5 values.
- Rolling means and standard deviations.
- Lagged atmospheric measurements.
- Differences and rates of change.
- Seasonal information represented using sine and cosine transformations.

### 3. Machine Learning Model

Lasso Regression is used as the regression model.

Lasso is a regularized linear regression algorithm that uses L1 regularization to control model complexity and can reduce the influence of less useful features.

The selected hyperparameters are:

| Parameter | Value |
|---|---|
| Model | Lasso Regression |
| Alpha | 0.1 |
| Fit intercept | True |

### 4. Validation Strategies

Three cross-validation strategies are used to evaluate model generalization:

- **Temporal validation:** evaluates performance across chronological data splits.
- **Spatial validation:** evaluates performance across spatially separated data.
- **Standard (random) validation:** evaluates performance using randomly distributed folds.

Each strategy uses five folds.

### 5. Training-Size Experiment

The impact of training-data quantity is investigated by training the model with different chronological portions of the training dataset:

- 10%
- 25%
- 50%
- 75%
- 100%

A fixed validation period is used to compare the results.

### 6. Independent Future Test

Finally, the selected model is trained on the complete development dataset and evaluated on an independent future test set.

The development data covers November 2016 to December 2024, while the future test period covers January 2025 to April 2026.

The future test set is kept separate from the model-development experiments.

## Evaluation Metrics

The following metrics are used:

| Metric | Purpose |
|---|---|
| RMSE | Measures the average magnitude of prediction errors, giving greater weight to large errors. |
| MAE | Measures the average absolute prediction error. |
| R² | Measures the proportion of target variance explained by the model. |
| MAPE | Measures percentage prediction error. |

RMSE is considered the primary evaluation metric.

MAPE is interpreted cautiously because it can become unstable when actual PM2.5 concentrations are close to zero.

## Results

### Cross-Validation Results

The following table presents the mean RMSE, MAE, and R² across five folds.

| Validation strategy | RMSE | MAE | R² |
|---|---:|---:|---:|
| Temporal | 9.5153 | 3.4997 | 0.1556 |
| Spatial | 9.2490 | 3.6025 | 0.1867 |
| Standard | 9.2643 | 3.5743 | 0.1827 |

The spatial and standard strategies achieve similar RMSE values. Temporal validation shows slightly higher error and greater variation across folds.

### Training-Size Results

| Training data | Number of observations | RMSE |
|---|---:|---:|
| 10% | 2,257 | 9.0424 |
| 25% | 5,644 | 8.9862 |
| 50% | 11,288 | 8.8685 |
| 75% | 16,932 | 8.8725 |
| 100% | 22,577 | 8.8283 |

The results generally show improved performance as more training observations are provided, although the improvement is relatively small.

### Independent Future Test Results

The final model is evaluated on 9,221 observations from the future test period.

| Metric | Result |
|---|---:|
| RMSE | 5.3709 |
| MAE | 3.3470 |
| R² | 0.3952 |
| MAPE | 82.2689% |

Monthly RMSE is also calculated to examine changes in prediction performance throughout the test period.

## Repository Structure

```text
pm25-forecasting/
│
├── data/
│   ├── processed/
│   │   └── shared_cleaned_dataset.csv
│   └── ...
│
├── notebooks/
│   └── ...
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── splits.py
│   ├── run_training.py
│   └── evaluate.py
│
├── results/
│   ├── hyperparameters.csv
│   ├── role3_results.csv
│   ├── role3_predictions.csv
│   ├── role3_test_predictions.csv
│   └── role3_experiments.csv
│
└── README.md
```

## How to Run the Project

### Requirements

Python 3 and the following main libraries are required:

- pandas
- NumPy
- scikit-learn
- Matplotlib

Install the main dependencies using:

```bash
pip install pandas numpy scikit-learn matplotlib
```

### Run the Evaluation

From the main project directory, execute:

```bash
python -m src.evaluate
```

The script evaluates the model and automatically generates the evaluation CSV files inside the `results/` directory.
### Run the Explainability Analysis (P2)

From the main project directory, execute:

```bash
python -m scripts.run_explicability
```

This generates:

- `results/feature_importance.csv`
- `results/ranking_stability.csv`
- `results/local_cases.csv`
- `figures/fig_importance.png`
## Conclusion

This project demonstrates the application of machine learning to daily PM2.5 forecasting using historical environmental and meteorological data.

The experiments highlight the importance of validation strategy, training-data quantity, and evaluation on independent future observations.

The final Lasso model achieves an RMSE of 5.3709 and an R² of 0.3952 on the independent future test set.

These results provide a basis for further improvements, including investigating additional predictive features, alternative regression algorithms, and more advanced temporal forecasting approaches.

## Limitations

- Environmental measurements may contain missing values.
- PM2.5 concentrations can exhibit substantial temporal and spatial variability.
- Lasso is a linear model and may not capture all nonlinear relationships.
- MAPE can be misleading when actual concentrations are close to zero.
- April 2026 represents a partial month in the independent test period.

Further research could investigate nonlinear machine learning models and more advanced time-series forecasting techniques.
