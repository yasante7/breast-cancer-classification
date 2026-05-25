# Breast Cancer Diagnostic Classification: An End-to-End Machine Learning Pipeline

This repository hosts a comprehensive machine learning project aimed at classifying breast masses as **Malignant** or **Benign**. Utilizing the **Breast Cancer Wisconsin (Diagnostic) Dataset**, the project demonstrates a full data science lifecycle—from exploratory data analysis and handling class imbalance to multi-model benchmarking and hyperparameter optimization.

---

## 🚀 Project Overview

The objective of this study is to leverage high-dimensional clinical data to improve early detection of breast cancer. By evaluating a suite of supervised learning algorithms, we identify the most robust predictive model to assist in clinical decision-making.

### Key Milestones:
- **Data Ingestion:** Processing 30 real-valued nucleus features from Fine Needle Aspirate (FNA) images.
- **Handling Imbalance:** Utilizing **SMOTE** to synthesize minority class samples.
- **Model Benchmarking:** Comparative analysis of 8 algorithms (Linear, Tree-based, Ensemble, and Neural Networks).
- **Optimization:** Fine-tuning via `HalvingGridSearchCV` for efficient high-performance discovery.

---

## 📊 Dataset: Breast Cancer Wisconsin (Diagnostic)

- **Source:** UCI Machine Learning Repository (University of Wisconsin).
- **Volume:** 569 instances.
- **Attributes:** 30 numerical features (Radius, Texture, Perimeter, Area, Smoothness, Compactness, Concavity, Concave Points, Symmetry, Fractal Dimension).
- **Target:** `Diagnosis` (M = Malignant, B = Benign).

---

## 🛠️ Data Science Lifecycle

### 1. Exploratory Data Analysis (EDA)
Comprehensive visualization of feature distributions and correlation matrices. 
- **Finding:** High multicollinearity observed among "perimeter", "area", and "radius" features.
- **Output:** Correlation heatmaps stored in `output/figures/`.

### 2. Preprocessing & Engineering
- **Encoding:** Categorical labels transformed for algorithmic compatibility.
- **Scaling:** Applied `StandardScaler` to normalize feature magnitudes.
- **Sampling:** Addressed the 63/37 class split using **SMOTE**, ensuring the model learns the nuances of malignant cases equally.

### 3. Modeling & Evaluation
We implemented and tuned the following architectures:
- **Linear:** Logistic Regression
- **Kernel-based:** SVM
- **Tree-based:** Decision Trees, Extra Trees
- **Ensembles:** Random Forest, Gradient Boosting (GBM), XGBoost
- **Connectionist:** Multi-Layer Perceptron (MLP/Neural Network)

### 4. Performance Benchmarking
| Model | Precision (Test) | Recall (Test) | F1-Score (Test) |
| :--- | :--- | :--- | :--- |
| **XGBoost** | **0.963** | **0.960** | **0.960** |
| Logistic Regression | 0.963 | 0.960 | 0.960 |
| SVM | 0.963 | 0.960 | 0.960 |
| Random Forest | 0.920 | 0.920 | 0.920 |

---

## 🏆 Final Model Selection: XGBoost

**XGBoost** was selected as the champion model for its:
1. **Generalizability:** Maintained a high F1-score across 10-fold cross-validation.
2. **Interpretability:** Provided clear feature importance rankings.
3. **Efficiency:** Extremely fast prediction latency (~2ms).

### Key Biological Markers
The model identified the following as top predictors for malignancy:
1. `perimeter3` (Worst Perimeter)
2. `concave_points3` (Worst Concave Points)
3. `area3` (Worst Area)

---

## 📁 Project Structure

```text
I:\Projects\Sterling\Client\
├── data/
│   ├── raw/                 # Source data (wdbc.data, wdbc.names)
│   └── processed/           # Resampled training sets (SMOTE outputs)
├── output/
│   ├── figures/             # Correlation heatmaps, distributions, ROC curves
│   └── models/              # Serialized (.pkl) optimized model files
├── data_analysis.ipynb      # End-to-end research & EDA notebook
├── data_analysis.py         # Production-ready Python script
├── Final Project.md         # Full research dissertation (Markdown)
└── README.md                # Project documentation
```

---

## ⚙️ Installation & Usage

### Setup
1. **Clone the project.**
2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn joblib
   ```
---

## 🎓 Acknowledgements
- **UCI Machine Learning Repository** for the dataset.
- SMOTE implementation approach inspired by Kaushal Shetty.
