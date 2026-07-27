# 💳 Credit Card Fraud & Real-Time Risk Engine

An end-to-end Machine Learning web application that detects anomalous credit card transactions in real-time, built with **XGBoost**, **Streamlit**, and **SHAP** for model explainability.

---

## 🎯 Key Features

* **Real-time Inference Engine:** Evaluates transaction risk probabilities using an XGBoost Classifier trained on 1,000,000+ records.
* **Explainable AI (SHAP):** Local waterfall feature attribution charts explaining *why* a specific transaction was flagged.
* **Interactive Streamlit UI:** Includes preset risk scenarios, custom sliders, color-coded risk gauges, and automated execution policy recommendations.
* **Class Imbalance Handling:** Uses SMOTE (Synthetic Minority Over-sampling) to handle extreme class imbalance.

---

## 🛠️ Tech Stack

* **Machine Learning:** XGBoost, Scikit-Learn, imbalanced-learn (SMOTE)
* **Explainability:** SHAP (SHapley Additive exPlanations)
* **Frontend Dashboard:** Streamlit, Plotly, Matplotlib
* **Data Processing:** Pandas, NumPy, Joblib

---

## 🚀 How to Run Locally

### 1. Clone Repository & Setup Environment
```bash
git clone <https://github.com/vushabhjain/credit-card-fraud-detectio.git>
cd fraud_detection_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

#### 2. Train the Model

python train_model.py


#### 3. Launch Streamlit Dashboard
streamlit run app.py


---

### Step 3: Create `requirements.txt`

This allows anyone cloning your repository to install all required dependencies with a single command.

Run this command in your active VS Code terminal:

```bash
pip freeze > requirements.txt