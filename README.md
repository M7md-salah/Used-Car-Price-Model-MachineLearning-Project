<div align="center">

# 🚗 Egypt Used Car Price Prediction

### Machine Learning regression project for estimating used-car prices in Egypt

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M7md-salah/Used-Car-Price-Model-MachineLearning-Project/blob/main/Egyptian_Used_Cars_Final.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-Not%20specified-lightgrey?style=flat-square)](LICENSE)

**Predict asking prices for used cars in the Egyptian market using an end-to-end machine-learning pipeline.**

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Model Development](#-model-development)
- [Evaluation Results](#-evaluation-results)
- [Final Performance](#-final-performance)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Using the Notebook](#-using-the-notebook)
- [Making a Prediction](#-making-a-prediction)
- [Technologies Used](#-technologies-used)
- [Team](#-team)
- [Acknowledgments](#-acknowledgments)
- [Limitations and Future Work](#-limitations-and-future-work)

---

## 🎯 Project Overview

This project builds a supervised machine-learning model that estimates the asking price of a used car listed in Egypt.

The project was created as the final capstone project for the **Introduction to Machine Learning Bootcamp** at the **Orange Digital Center (ODC)**. It received a final grade of **98.60%**.

The complete workflow is implemented in:

```text
Egyptian_Used_Cars_Final.ipynb
```

The notebook explains each project stage, including:

1. Loading and inspecting the dataset
2. Cleaning and validating the data
3. Performing exploratory data analysis
4. Engineering and encoding features
5. Splitting the data into training and testing sets
6. Training baseline regression models
7. Comparing model performance
8. Tuning the best model
9. Saving the final prediction pipeline
10. Using the model to predict a new car price

---

## ❓ Problem Statement

Used-car prices depend on many factors, including:

- Brand and model
- Production year
- Mileage
- Transmission type
- Location
- Color
- Available features
- Listing date
- Market supply and demand

Manually comparing all of these factors is difficult. The goal of this project is to learn patterns from Egyptian used-car listings and produce a numerical price estimate in **Egyptian Pounds (EGP)**.

```text
Input:
  Car information and listing characteristics

Output:
  Estimated used-car price in EGP
```

This is a **supervised regression problem** because the model learns from examples containing a known price and predicts another numeric price.

---

## 📊 Dataset

The dataset contains used-car listings from **August 2025** and includes **24,688 raw listings**.

| Dataset stage | Rows | Excluded |
|---:|---:|---:|
| Raw dataset | 24,688 | — |
| Rows with missing price | 24,579 | 109 |
| Duplicate rows | 24,454 | 125 |
| Final cleaned dataset | 24,454 | — |

> The notebook applies cleaning to an in-memory copy of the raw dataset and does not modify the original source file.

### Raw dataset

The notebook loads the raw listing data from:

```text
data/row/cars_2025.csv
```

### Cleaned dataset

The cleaned dataset used for modeling is:

```text
data/processed/used_cars_cleaned.csv
```

### Main features

| Feature | Description |
|---|---|
| `company` | Car manufacturer |
| `model` | Specific car model |
| `year` | Manufacturing year |
| `mileage_km` | Distance driven in kilometres |
| `transmission` | Automatic or manual transmission |
| `color` | Exterior car color |
| `location` | Listing location |
| `features` | Available car features as text |
| `date_posted` | Date on which the listing was posted |
| `price_egp` | Listing price in Egyptian Pounds |

---

## 🔄 Project Workflow

### 1. Dataset Inspection

The notebook begins by:

- Loading the raw CSV file
- Checking the number of rows and columns
- Reviewing column data types
- Identifying missing values
- Inspecting sample records
- Examining the price format

The original price values are stored as text, for example:

```text
1,640,000 EGP
```

They must therefore be converted into numeric values before modeling.

---

### 2. Data Cleaning

The cleaning stage performs the following actions:

1. Parses the `price` text and creates a numeric `price_egp` column
2. Removes listings with no available price
3. Removes exact duplicate listings
4. Investigates suspicious manufacturing years
5. Parses mileage text into numeric kilometres
6. Attempts to recover transmission information from the listing features
7. Saves the final cleaned data for reuse

The cleaned dataset contains **24,454 rows**.

---

### 3. Missing Data

The cleaned dataset contains missing values that are handled during feature engineering:

| Column | Missing percentage |
|---|---:|
| `mileage_km` | 5.64% |
| `transmission` | 41.17% |

Missing mileage values are not filled with one global value only. The project uses a hierarchy of more specific median lookup values.

---

### 4. Exploratory Data Analysis

The notebook creates visualizations to investigate:

- Distribution of used-car prices
- Distribution of manufacturing years
- Median price by model year
- The most common car brands
- Price differences between transmission types
- Relationship between mileage and price
- Missing-value patterns
- Correlation patterns

The raw price distribution is highly skewed. The project therefore creates a logarithmic target for model training.

---

### 5. Feature Engineering

The notebook converts the original data into model-ready features.

#### Target variable

The original target is transformed using:

```python
log_price = np.log1p(price_egp)
```

After the model generates a prediction, the logarithmic value is converted back to EGP using:

```python
predicted_price = np.expm1(predicted_log_price)
```

#### Additional features

| Engineered feature | Purpose |
|---|---|
| `car_age` | Measures the difference between the reference year and the model year |
| `listing_age_days` | Measures how recently the listing was posted |
| `mileage_per_year` | Estimates average annual mileage |
| `has_ac` | Indicates whether air conditioning is listed |
| `has_power_steering` | Indicates whether power steering is listed |
| `has_remote_control` | Indicates whether remote central locking is listed |
| `feature_count` | Counts the listed features |
| `mileage_is_missing` | Marks rows with missing mileage |
| `transmission_is_missing` | Marks rows with missing transmission |
| `_freq` features | Encode how frequently a category appears |
| `_te` features | Encode category averages using target encoding |
| `color_*` features | Represent colors as numeric binary columns |

---

### 6. Hierarchical Mileage Imputation

Missing mileage values are estimated using this priority order:

1. Median mileage for the same **company, model, and year**
2. Median mileage for the same **company and model**
3. Median mileage for the same **company**
4. Global median mileage from the training set

All lookup tables are built using the **training data only**, preventing the test set from influencing the imputed values.

---

### 7. Categorical Encoding

The project uses several encoding methods:

| Method | Columns |
|---|---|
| Binary encoding | Transmission, feature flags |
| One-hot encoding | Transmission and color |
| Frequency encoding | Company, model, location |
| Target encoding | Company, model, location |

Target encoding is smoothed with a minimum leaf size of five and smoothing value of ten.

---

### 8. Train-Test Split

The cleaned data is divided into:

- **80% training data**
- **20% testing data**

The split uses a random state of `42` and is stratified by manufacturing-year buckets.

```text
Training rows: 19,563
Testing rows:   4,891
```

---

## 🤖 Model Development

The notebook trains and compares four baseline models:

| Model | Role |
|---|---|
| `DummyRegressor` | Simple median-price baseline |
| `LinearRegression` | Linear relationship baseline |
| `DecisionTreeRegressor` | Non-linear single-tree model |
| `RandomForestRegressor` | Ensemble of 100 decision trees |

Predictions are generated in log-price units and converted back to EGP.

### Evaluation metrics

#### Mean Absolute Error (MAE)

The average absolute distance between the actual and predicted prices:

```text
MAE = mean(|actual price - predicted price|)
```

Lower MAE is better.

#### Root Mean Squared Error (RMSE)

Measures average prediction error while assigning more weight to large errors:

```text
RMSE = sqrt(mean((actual price - predicted price)²))
```

Lower RMSE is better.

#### R² Score

Measures how much variance in the target is explained by the model:

```text
R² = 1 - unexplained variance / total variance
```

Higher R² is better. A value of `1.0` represents a perfect fit.

---

## 📈 Evaluation Results

### Baseline model comparison

| Model | MAE (EGP) | RMSE (EGP) | R² |
|---|---:|---:|---:|
| Dummy Regressor | — | — | — |
| Linear Regression | — | — | — |
| Decision Tree | — | — | — |
| Random Forest — 100 trees | — | — | — |

> The exact baseline values should be copied from the executed notebook output. The reported final tuned-model metrics are documented below.

---

## 🏆 Final Performance

The best model is a **Tuned Random Forest Regressor** with:

- 200 estimators
- Random state 42
- Logarithmic target transformation
- A final test set of 4,891 listings

### Mainstream-market test subset

A separate evaluation excludes extremely high-price listings:

```text
Maximum price: 5,000,000 EGP
Subset size: 4,837 listings
```

| Metric | Mainstream Value |
|---|---:|
| MAE | ~121,259 EGP |
| R² | ~0.8253 |

### Full test set

| Metric | Full-Test Value |
|---|---:|
| MAE | ~565,695 EGP |
| Listings | 4,891 |

The difference is primarily caused by **rare, very expensive vehicles**, which create a long right tail in the price distribution.

---

## 📁 Project Structure

```text
Used-Car-Price-Model-MachineLearning-Project/
│
├── Egyptian_Used_Cars_Final.ipynb
│   └── Complete end-to-end machine-learning notebook
│
└── README.md
    └── Project documentation
```

> At present, this repository contains the main Jupyter Notebook and README. The notebook also references CSV and saved-model paths that should be added to the repository or manually provided when running the notebook locally.

---

## 🚀 Getting Started

### Option 1: Open in Google Colab

1. Click the **Open in Colab** badge at the top of this README.
2. Sign in to Google Colab.
3. Upload or mount the project data.
4. Run the notebook cells from top to bottom.

### Option 2: Run locally

#### 1. Clone the repository

```bash
git clone https://github.com/M7md-salah/Used-Car-Price-Model-MachineLearning-Project.git
cd Used-Car-Price-Model-MachineLearning-Project
```

#### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

#### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib category_encoders jupyter
```

#### 4. Launch Jupyter

```bash
jupyter notebook
```

Then open:

```text
Egyptian_Used_Cars_Final.ipynb
```

### Python compatibility

The notebook metadata specifies Python **3.10**.

---

## ▶️ Using the Notebook

Follow the stages in the notebook in order:

```text
Stage 0: Environment Setup
Stage 1: Dataset Inspection
Stage 2: Data Cleaning
Stage 3: Exploratory Data Analysis
Stage 4: Feature Engineering and Preprocessing
Stage 5: Baseline Model Training
Stage 6: Hyperparameter Tuning
Stage 7: Final Validation
Stage 8: Final Assembly
```

### Important path behavior

The notebook searches for a project root containing:

```text
data/processed/used_cars_cleaned.csv
```

If your local folder structure is different, update:

```python
ROOT = "/your/project/folder"
```

Do not run the notebook out of order because later stages depend on variables created by earlier stages.

---

## 🔮 Making a Prediction

A trained model can be used by providing the required car details and passing their encoded values to the final prediction pipeline.

Conceptually:

```python
prediction = model.predict(input_features)
predicted_price_egp = np.expm1(prediction)
print(f"Estimated price: {predicted_price_egp[0]:,.0f} EGP")
```

The prediction is in **Egyptian Pounds (EGP)** and should be treated as an estimate rather than a guaranteed market value.

---

## 🛠️ Technologies Used

- Python
- Jupyter Notebook
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Category Encoders
- Joblib

---

## 👨‍💻 Team

- **Mohamed Salah Al-Dien** — [LinkedIn](https://www.linkedin.com/in/mohamed-salah-al-dien-556441262)
- **Mina**
- **Fady**
- **Kerolous**

---

## 🙏 Acknowledgments

Special thanks to:

- Orange Digital Center
- ODC machine-learning instructors and mentors
- The bootcamp participants who contributed to the project

---

## ⚠️ Limitations and Future Work

### Current limitations

- The dataset represents listings from August 2025.
- Market conditions can change rapidly.
- Asking prices may differ from actual sale prices.
- The full test set has a small number of extremely expensive vehicles that increase error.
- Missing transmission values form a large portion of the dataset.
- The repository does not yet contain a saved model or application interface.

### Recommended improvements

- Publish a cleaned CSV dataset and dataset source
- Add a `requirements.txt` or `environment.yml`
- Add a `LICENSE`
- Save the trained model with `joblib`
- Add a reusable preprocessing and prediction script
- Add cross-validation instead of a single train-test split
- Compare Gradient Boosting, XGBoost, and LightGBM
- Add SHAP or feature-importance explanations
- Create a Streamlit or Flask prediction interface
- Add unit tests and data validation
- Include screenshots or saved evaluation plots
- Add reproducible setup instructions

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Make and test your changes
4. Submit a pull request

---

<div align="center">

### Built for learning, analysis, and used-car price estimation in Egypt

</div>
