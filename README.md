# Remaining Useful Life Prediction using Statistical and Deep Learning Methods

### NASA CMAPSS Dataset

## 📌 Project Overview

This project focuses on **Remaining Useful Life (RUL) prediction** for aircraft engines using the **NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation)** dataset.
The goal is to compare **statistical machine learning methods** with **deep learning approaches** for predictive maintenance in a big data setting.

The project is developed as part of the course **Statistical Methods in AI for Big Data Analysis**.

---

## 🎯 Objectives

* Perform a **common data preprocessing pipeline** for all models
* Implement and evaluate different prediction models:

  * **XGBoost (statistical / tree-based model)**
  * **CNN (Convolutional Neural Network)**
  * **LSTM (Long Short-Term Memory Network)**
* Compare models using **standard regression metrics** and **domain-specific NASA scoring**
* Analyze trade-offs between **accuracy, safety, and interpretability**

---

## 📊 Dataset Description

* **Source**: NASA CMAPSS Turbofan Engine Degradation Dataset
* **Task**: Predict Remaining Useful Life (RUL) in engine cycles
* **Data characteristics**:

  * Multivariate time-series sensor data
  * Multiple engines with run-to-failure trajectories
  * Large-scale, noisy, and high-dimensional data

---

## 🛠 Data Preprocessing (Common for All Models)

All models share the same preprocessing pipeline to ensure fair comparison:

* Removal of non-informative sensors
* Normalization / standardization of sensor readings
* RUL computation from engine failure cycles
* Optional RUL capping (e.g., max RUL = 125 cycles)
* Train/test split based on engine IDs

---

## 🤖 Models Implemented

### 1️⃣ XGBoost (Tree-Based Statistical Model)

* Gradient boosting decision trees
* Treats data as tabular (non-sequential)
* Strong baseline for regression tasks
* Provides **feature importance and interpretability**

### 2️⃣ CNN (Convolutional Neural Network)

* Learns local temporal patterns
* Extracts degradation features from sensor windows
* Effective for pattern recognition

### 3️⃣ LSTM (Long Short-Term Memory Network)

* Explicit temporal modeling
* Captures long-term degradation trends
* Well-suited for sequential time-series data

---

## 📐 Evaluation Metrics

To ensure both **statistical accuracy** and **operational safety**, multiple metrics are used:

### Standard Regression Metrics

* **MAE (Mean Absolute Error)**
  Average absolute error in RUL prediction (in cycles)

* **RMSE (Root Mean Squared Error)**
  Penalizes large prediction errors

* **R² (Coefficient of Determination)**
  Measures explained variance

* **MAPE (Mean Absolute Percentage Error)**
  Relative prediction error (may be unstable near RUL ≈ 0)

### NASA CMAPSS Scoring Function

* Asymmetric evaluation metric used by NASA
* Penalizes **overestimation of RUL** more than underestimation
* Reflects **real-world operational risk**
* Lower score indicates safer predictions

---

## 🚀 Key Findings

* Deep learning models (CNN, LSTM) often achieve lower RMSE
* XGBoost provides:

  * Competitive performance
  * Better interpretability
  * More conservative (safer) RUL predictions in some cases
* NASA score reveals risks that are not visible through RMSE alone

---

## 📈 Model Comparison

Models are compared under identical conditions:

* Same preprocessing
* Same train/test split
* Same evaluation metrics

This ensures a **fair and reproducible comparison**.

---

## ✅ Conclusion

This project demonstrates how **statistical machine learning and deep learning models** can be applied and compared for RUL prediction on large-scale industrial datasets.
The inclusion of the **NASA scoring function** highlights the importance of domain-specific evaluation beyond standard accuracy metrics.

---

## 🔧 Future Work

* Hyperparameter optimization
* Ensemble methods
* Uncertainty estimation
* Real-time RUL prediction
