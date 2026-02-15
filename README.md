# Breast Cancer ML Classification Dashboard

**M.Tech (AIML/DSE) · Machine Learning Assignment 2 · BITS Pilani WILP**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP.streamlit.app)

> **Live App →** [https://YOUR-APP.streamlit.app](https://YOUR-APP.streamlit.app)

---

## a. Problem Statement

Breast cancer is one of the most prevalent and life-threatening diseases worldwide. Early and accurate diagnosis is critical for improving patient outcomes and treatment efficacy. This project implements and evaluates **six supervised machine learning classification models** on the Wisconsin Breast Cancer Diagnostic dataset to classify breast tumours as **malignant (cancerous, class 0)** or **benign (non-cancerous, class 1)** based on 30 numerical features extracted from digitized images of fine needle aspirate (FNA) samples of breast masses.

The objective is to:
- Implement six standard ML classification algorithms on the same dataset
- Evaluate each model using six industry-standard performance metrics
- Compare and analyse model performance to identify the best classifier
- Deploy an interactive, user-friendly Streamlit web application for real-time inference

---

## b. Dataset Description

| Property | Details |
|----------|---------|
| **Name** | Wisconsin Breast Cancer Diagnostic (WBCD) |
| **Source** | UCI Machine Learning Repository / `sklearn.datasets` |
| **Instances** | 569 |
| **Features** | 30 (all numeric, continuous) |
| **Target Variable** | Binary — `0`: Malignant · `1`: Benign |
| **Class Distribution** | 212 Malignant (37.3%) · 357 Benign (62.7%) |
| **Train / Test Split** | 80% training (455 samples) · 20% testing (114 samples) |
| **Split Strategy** | Stratified · `random_state=42` |
| **Preprocessing** | `StandardScaler` applied to all features before training |

### Feature Description

The 30 features are computed from digitized FNA images of breast masses. For each of **10 cell nucleus characteristics**, three statistics are captured: **mean**, **standard error (SE)**, and **worst** (largest value of three measurements). The 10 base characteristics are:

| # | Characteristic | Description |
|---|---------------|-------------|
| 1 | Radius | Mean distance from center to perimeter points |
| 2 | Texture | Standard deviation of gray-scale values |
| 3 | Perimeter | Tumour perimeter |
| 4 | Area | Tumour area |
| 5 | Smoothness | Local variation in radius lengths |
| 6 | Compactness | Perimeter² / Area − 1.0 |
| 7 | Concavity | Severity of concave portions of contour |
| 8 | Concave Points | Number of concave portions of contour |
| 9 | Symmetry | Tumour symmetry |
| 10 | Fractal Dimension | Coastline approximation − 1 |

---

## c. Models Used

### Comparison Table

| ML Model                 | Accuracy   | AUC        | Precision  | Recall     | F1         | MCC        |
| ------------------------ | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| Logistic Regression      | **0.9825** | **0.9954** | **0.9861** | **0.9861** | **0.9861** | **0.9623** |
| Decision Tree            | 0.9123     | 0.9157     | 0.9559     | 0.9028     | 0.9286     | 0.8174     |
| kNN                      | 0.9561     | 0.9788     | 0.9589     | 0.9722     | 0.9655     | 0.9054     |
| Naive Bayes              | 0.9298     | 0.9868     | 0.9444     | 0.9444     | 0.9444     | 0.8492     |
| Random Forest (Ensemble) | 0.9561     | 0.9939     | 0.9589     | 0.9722     | 0.9655     | 0.9054     |
| XGBoost (Ensemble)       | 0.9561     | 0.9901     | 0.9467     | **0.9861** | 0.9660     | 0.9058     |

> **Bold** = best value per column · Evaluated on 114-sample held-out test set · All models trained with `StandardScaler` normalization

---

### Observations

| ML Model                     | Observation about model performance                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Logistic Regression**      | Clear top performer across all metrics — accuracy **98.25%**, highest AUC **0.9954**, F1 **0.9861**, and MCC **0.9623**. The near-identical precision and recall (both 0.9861) indicate extremely balanced classification with very few false positives and false negatives — crucial in clinical screening. Results strongly suggest the classes are close to linearly separable in the standardized feature space. Additionally, its interpretability and probabilistic outputs make it the most defensible deployment choice in regulated medical environments. |
| **Decision Tree**            | Weakest model, but not as poor as previously stated — accuracy **91.23%**, AUC **0.9157**, MCC **0.8174**. Performance indicates variance issues typical of unpruned trees. Recall of **0.9028** implies ~9–10% of malignant cases misclassified — still clinically risky. Proper pruning (`max_depth`, `min_samples_split`) or using it within an ensemble (bagging/boosting) substantially improves robustness.                                                                                                                                                  |
| **kNN**                      | Strong mid-tier performance — accuracy **95.61%**, AUC **0.9788**, F1 **0.9655**. High recall (**0.9722**) shows good sensitivity. Performance depends heavily on scaling (correctly applied). Default `k=5` works well, but systematic cross-validation over odd k values may yield marginal gains. Inference remains computationally expensive (O(n)), limiting scalability in production systems.                                                                                                                                                               |
| **Naive Bayes**              | Accuracy **92.98%** with strong AUC **0.9868** despite independence assumption violations (many breast cancer predictors are correlated). Identical precision and recall (0.9444) show balanced probabilistic separation. Fastest to train and computationally lightweight. Serves as a valuable baseline but lacks the discriminative strength of linear or ensemble methods here.                                                                                                                                                                                |
| **Random Forest (Ensemble)** | Accuracy **95.61%**, AUC **0.9939** (second highest after Logistic Regression), F1 **0.9655**. Bagging significantly reduces variance compared to a single Decision Tree. Balanced precision and recall (0.9722) indicate stable generalization. While strong, it does not outperform Logistic Regression on this dataset — suggesting limited nonlinear gain. Feature importance analysis would likely highlight `worst_area`, `worst_perimeter`, and `mean_concave_points` as dominant predictors.                                                               |
| **XGBoost (Ensemble)**       | Accuracy **95.61%**, AUC **0.9901**, highest recall among ensemble models (**0.9861**), and F1 **0.9660** (slightly above Random Forest). Boosting improves sensitivity by iteratively correcting prior errors. However, it still does not surpass Logistic Regression on this dataset, reinforcing the hypothesis of near-linear separability. Its advantage would likely increase on larger or noisier datasets where sequential error correction becomes more impactful.                                                                                        |


---

## d. Project Structure

```
breastcancer-ml-app/
│
├── app.py                  ← Main Streamlit application
├── requirements.txt        ← All Python dependencies
├── README.md               ← This file
│
└── data/
    └── test_data.csv          ← ⭐ Pre-split test set (114 samples, 30 features + target)
│                              [Extra effort: included for evaluator convenience]
│
└── model/
    └── train_models.py     ← Full training script — all 6 models, metrics, pickle save
```

> **Note on `test_data.csv`:** This file contains the 20% held-out test split (114 rows × 31 columns including `target`) and is provided as an **additional resource** so evaluators can immediately use the **Upload CSV** feature in the Streamlit app without needing to prepare their own data. This was added beyond the assignment requirements as a quality-of-life improvement.

---

## e. Streamlit App Features

The deployed app satisfies all required features and includes several additions:

| Feature | Status | Description |
|---------|--------|-------------|
| Upload CSV | ✅ Required | Upload test CSV (30 features + optional target) for batch inference |
| Model Dropdown | ✅ Required | Select from all 6 implemented classifiers |
| Evaluation Metrics | ✅ Required | Accuracy, AUC, Precision, Recall, F1, MCC as metric cards |
| Confusion Matrix | ✅ Required | Dark-themed heatmap (Malignant vs Benign) |
| Classification Report | ✅ Extra | Per-class precision/recall/F1 table |
| Probability Distribution | ✅ Extra | Prediction confidence histogram split by class |
| Download Test CSV | ✅ Extra | Pre-split test set downloadable directly from sidebar |
| Comparison Table | ✅ Extra | All 6 models side-by-side, best values highlighted green |
| Bar Chart Comparison | ✅ Extra | Per-metric visual comparison with value labels |
| Dataset Explorer | ✅ Extra | Sample data, class distribution pie chart, feature statistics |
| Download Predictions | ✅ Extra | Export predictions + probabilities as CSV |

---

## f. Setup & Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/ihamdaan/breastcancer-ml-app.git
cd breastcancer-ml-app


# 2. Create virtual environment

# Windows
python -m venv venv

# Mac / Linux
python3 -m venv venv


# 3. Activate virtual environment

# Windows (PowerShell)
venv\Scripts\activate

# Windows (Git Bash)
source venv/Scripts/activate

# Mac / Linux
source venv/bin/activate


# 4. Upgrade pip (recommended)
python -m pip install --upgrade pip


# 5. Install dependencies
pip install -r requirements.txt


# 6. (Optional) Retrain and save models
python model/train_models.py


# 7. Launch the Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## g. Deployment

**Platform:** Streamlit Community Cloud (Free Tier)

**Live URL:** [https://YOUR-APP.streamlit.app](https://YOUR-APP.streamlit.app)

Deployment steps:
1. Push all code to this GitHub repository
2. Visit [streamlit.io/cloud](https://streamlit.io/cloud) → Sign in with GitHub
3. Click **New App** → Select `ihamdaan/breastcancer-ml-app`
4. Branch: `main` · App file: `app.py`
5. Click **Deploy** — live in ~2 minutes

> If the app goes to sleep (Streamlit free tier), click **"Wake up"** and wait ~60 seconds.

---

## h. Requirements

```
streamlit
scikit-learn
numpy
pandas
matplotlib
seaborn
xgboost
```

---

## i. Technologies Used

| Tool / Library | Purpose |
|----------------|---------|
| Python 3.11+ | Core programming language |
| scikit-learn | ML models, preprocessing, evaluation metrics |
| XGBoost | Gradient boosting ensemble model |
| pandas / numpy | Data manipulation and numerical computation |
| matplotlib / seaborn | Visualization (confusion matrix, charts) |
| Streamlit | Interactive web application framework |
| Streamlit Community Cloud | Free deployment platform |

---

## j. References

- Wolberg, W.H., Street, W.N., & Mangasarian, O.L. (1995). *Breast Cancer Wisconsin (Diagnostic) Data Set*. UCI Machine Learning Repository.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
- Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD '16.