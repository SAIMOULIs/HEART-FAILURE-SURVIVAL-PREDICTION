# ❤️ Heart Failure Survival Prediction — Clinical Decision Support System (CDSS)

> A production-grade, AI-powered Clinical Decision Support System for predicting heart failure patient survival using a hybrid stacking ensemble of machine learning models.

---

## 🧠 Overview

This project is a full-stack Clinical Decision Support System (CDSS) built as a final-year Computer Science Engineering project. It combines advanced machine learning techniques with a modern web interface to assist clinicians in predicting the survival probability of heart failure patients.

### Key Highlights
- **Hybrid Stacking Ensemble** — 7 base learners (Random Forest, XGBoost, LightGBM, SVM, Logistic Regression, KNN, Decision Tree) + meta-learner
- **Hyperparameter Tuning** — Optuna-based Bayesian optimization
- **LIME Explainability** — Local Interpretable Model-agnostic Explanations for clinical transparency
- **REST API Backend** — Flask-based API with strict clinical data validation
- **React Frontend** — Modern dashboard with real-time predictions and visualizations
- **Statistical Analysis** — McNemar's test and significance testing for model comparison

---

## 🗂️ Project Structure

```
HEART/
├── app.py                  # Flask REST API backend
├── main.py                 # CLI entry point (training + evaluation)
├── train_pipeline.py       # Scikit-Learn pipeline trainer
├── config.py               # Global configuration and paths
├── requirements.txt        # Python dependencies
├── feature_order.json      # Feature ordering for inference
├── best_threshold.json     # Optimal decision threshold
├── dataset_stats.json      # Dataset statistics for dashboard
├── data/                   # Dataset directory
├── src/
│   ├── models.py           # Model definitions (base + meta learners)
│   ├── train.py            # Training logic
│   ├── evaluate.py         # Evaluation metrics
│   ├── tuning.py           # Hyperparameter tuning (Optuna)
│   ├── preprocessing.py    # Data preprocessing pipeline
│   ├── pipeline.py         # Scikit-Learn pipeline assembly
│   ├── visualize.py        # Chart and plot generation
│   ├── lime_explain.py     # LIME explainability
│   └── significance.py     # Statistical significance testing
└── frontend/               # React.js web dashboard
```

---

## 📸 Screenshots & Demo

> **Note for SAIMOULI:** You can replace these placeholder images with actual screenshots of your running project! Just upload the images to your GitHub repository and update the links below.

### 🏥 Clinical Dashboard
![Clinical Dashboard Placeholder](https://via.placeholder.com/800x400.png?text=Upload+Your+Dashboard+Screenshot+Here)

### 📈 LIME Feature Explanation
![LIME Explanation Placeholder](https://via.placeholder.com/800x400.png?text=Upload+Your+LIME+Explanation+Screenshot+Here)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Node.js 16+ (for the frontend)

### 1. Clone the Repository
```bash
git clone https://github.com/SAIMOULIs/HEART-FAILURE-SURVIVAL-PREDICTION.git
cd HEART-FAILURE-SURVIVAL-PREDICTION
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python main.py
```
> This trains the stacking ensemble, performs hyperparameter tuning, and saves the pipeline artifacts.

### 4. Run the Backend API
```bash
python app.py
```
> API runs at `http://localhost:5000`

### 5. Run the Frontend
```bash
cd frontend
npm install
npm start
```
> Dashboard runs at `http://localhost:3000`

---

## 🤖 Machine Learning Pipeline

| Component | Details |
|---|---|
| **Dataset** | UCI Heart Failure Clinical Records |
| **Base Learners** | Random Forest, XGBoost, LightGBM, SVM, Logistic Regression, KNN, Decision Tree |
| **Meta-Learner** | Logistic Regression (stacking) |
| **Tuning** | Optuna Bayesian Optimization |
| **Evaluation** | Accuracy, AUC-ROC, F1, Precision, Recall |
| **Explainability** | LIME (Local Interpretable Model-agnostic Explanations) |

---

## 📊 Results

The stacking ensemble achieves superior performance compared to individual classifiers, with detailed comparison available in the CLI output after training. Statistical significance is validated using McNemar's test.

---

## 🛠️ Tech Stack

**Backend:** Python, Flask, Scikit-Learn, XGBoost, LightGBM, Optuna, LIME, Pandas, NumPy  
**Frontend:** React.js, Chart.js  
**Database:** SQLite (patient record storage)  

---

## 📄 License

This project is for academic purposes. See [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as a Final Year CSE Project — Heart Failure Clinical Decision Support System.
