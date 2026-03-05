# DigiCow Adoption Prediction Challenge

## Project Overview

This project focuses on predicting the likelihood that a smallholder farmer will adopt an improved agricultural practice after receiving training through DigiCow’s digital agricultural support platform.

While agricultural training improves knowledge, **actual adoption of improved practices remains inconsistent**. Predicting adoption early allows organisations to:

* Prioritize extension follow-ups
* Target farmers who need additional support
* Improve extension program design
* Increase adoption rates and productivity

This project builds **machine learning models that estimate adoption probabilities within three time horizons** after the first training session:

* **7 days**
* **90 days**
* **120 days**

The models are trained **using only the information available at the time of training**, simulating real-world deployment conditions.

---

# Project Objectives

The main objectives of this project are:

1. Build predictive models that estimate the probability of adoption.
2. Identify patterns and signals that influence farmer adoption behaviour.
3. Evaluate multiple machine learning algorithms.
4. Optimize models for probabilistic predictions using **log loss** and **AUC metrics**.
5. Generate predictions suitable for **competition submission and deployment scenarios**.

---

# Repository Structure

```
DigiCow-Adoption-Prediction
│
├── model_real.ipynb        # Main notebook containing the full ML workflow
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── outputs/
│   ├── predictions.csv
│   └── submission.csv
│
└── README.md
```

---

# Machine Learning Workflow

The notebook implements a **full end-to-end ML pipeline**, including:

1. Data loading
2. Data preprocessing
3. Feature engineering
4. Model benchmarking
5. Model training
6. Model evaluation
7. Probability calibration
8. Prediction generation
9. Submission formatting

---

# Libraries and Tools Used

The project uses the following Python libraries:

* **Pandas** – data manipulation
* **NumPy** – numerical computing
* **Scikit-learn** – ML models and pipelines
* **LightGBM** – gradient boosting model
* **Seaborn & Matplotlib** – data visualization
* **LazyPredict** – baseline model benchmarking
* **SciPy** – optimization utilities

---

# Data Preprocessing

Several preprocessing steps were implemented to prepare the dataset for modelling.

### 1. Handling Dates

Date features such as:

```
first_training_date
```

were converted to **datetime format** to enable temporal analysis.

---

### 2. Missing Value Handling

Missing values were handled using:

```
SimpleImputer
```

Strategies included:

* Mean imputation for numeric variables
* Most frequent value for categorical features

---

### 3. Encoding Categorical Variables

Categorical features were encoded using:

* **Label Encoding**
* **One Hot Encoding**

This ensures machine learning algorithms can interpret categorical information.

---

### 4. Feature Scaling

Numerical features were standardized using:

```
StandardScaler
```

This improves performance for algorithms sensitive to feature magnitude.

---

# Train/Test Split

The dataset was split into training and validation sets using:

```
train_test_split
```

Configuration:

* **Test size:** 25%
* **Random seed:** 42
* **Stratified sampling** to preserve class distribution

---

# Model Benchmarking

To quickly evaluate a wide range of algorithms, the project uses:

```
LazyPredict
```

This automatically compares dozens of models and ranks them by performance.

This step helps identify promising algorithms before deeper optimization.

---

# Models Implemented

Several machine learning models were tested and evaluated.

---

## Logistic Regression

A baseline linear model used for probabilistic classification.

Configuration:

* Balanced class weights
* Increased iterations for convergence

Advantages:

* Interpretable
* Fast training
* Good baseline performance

---

## Decision Tree

A tree-based model capturing nonlinear feature interactions.

Parameters tuned include:

* Maximum depth
* Minimum samples per leaf
* Minimum samples per split

Class weights were applied to address **class imbalance**.

---

## Extra Trees Classifier

An ensemble model similar to Random Forest but with more randomness.

Key parameters:

* 300 estimators
* Feature subsampling
* Depth control
* Regularization through leaf constraints

Benefits:

* Reduced variance
* Strong performance on structured data

---

## LightGBM (Primary Model)

The primary gradient boosting model used in this project is **LightGBM**.

Configuration includes:

```
n_estimators = 2000
learning_rate = 0.03
num_leaves = 31
max_depth = 6
min_child_samples = 50
subsample = 0.8
colsample_bytree = 0.8
reg_alpha = 1.0
reg_lambda = 2.0
```

Regularization techniques were used to:

* Prevent overfitting
* Improve generalization
* Stabilize probability predictions

---

# Model Evaluation

Two major metrics were used for evaluation.

### Log Loss

Measures the quality of probability predictions.

Lower values indicate better calibrated probabilities.

```
log_loss
```

---

### ROC-AUC Score

Measures the ability of the model to distinguish between classes.

```
roc_auc_score
```

Higher AUC values indicate better discrimination ability.

---

# Probability Calibration

Probability outputs were calibrated to improve prediction reliability.

Methods used include:

* **Isotonic Regression**
* **Calibration Curves**

Calibration ensures that predicted probabilities align with real-world likelihoods.

Example:

```
IsotonicRegression
calibration_curve
```

This is particularly important in decision-support systems.

---

# Model Training Function

A reusable evaluation function was implemented:

```
train_test_eval()
```

This function:

1. Trains the model
2. Generates predictions
3. Computes log loss
4. Computes AUC
5. Prints performance metrics

This simplifies comparing multiple models consistently.

---

# Reproducibility

To ensure consistent results, a global random seed was used:

```
SEED = 42
np.random.seed(SEED)
```

This guarantees repeatable experiments across runs.

---

# Prediction Generation

After training the best-performing models, predictions were generated for the test dataset.

The outputs include **probabilities of adoption** for the specified time horizons.

---

# Submission File

The final output is formatted according to the competition requirements.

Typical structure:

```
farmer_id | prob_7_days | prob_90_days | prob_120_days
```

Where each column represents the predicted probability of adoption within the given timeframe.

---

# Key Insights

Key lessons from this project include:

* Tree-based models outperform simple linear models.
* LightGBM provides strong performance on tabular datasets.
* Calibration improves reliability of probability predictions.
* Handling class imbalance is crucial for adoption prediction tasks.

---

# Potential Improvements

Future improvements may include:

* Advanced feature engineering
* Time-based behavioral features
* Cross-validation stacking
* Ensemble learning
* Hyperparameter optimization using Optuna
* SHAP explainability analysis

---

# How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/digicow-adoption-prediction.git
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn lightgbm seaborn matplotlib lazypredict scipy
```

### 3. Run the notebook

```bash
jupyter notebook model_real.ipynb
```

---

# Author

**Olufisayo Ayomide**

Data Scientist | Machine Learning Engineer | Geospatial Researcher

Interests:

* Machine Learning
* Agricultural AI
* Climate and Environmental Data
* AI for Development


