# Customer Churn Prediction

A Machine Learning project that predicts whether a telecom customer is likely to leave the company.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Streamlit

## Machine Learning Models
1. Logistic Regression
2. Random Forest
3. XGBoost

## Features
- Predict customer churn.
- Calculate churn probability.
- Display customer risk level.
- Choose between three ML models.
- Interactive Streamlit interface.

## Project Structure
- `api/` – FastAPI backend
- `app/` – Streamlit frontend
- `data/` – Dataset
- `models/` – Trained ML models
- `notebooks/` – Jupyter Notebook

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Start FastAPI**
```bash
uvicorn api.main:app --reload
```

**3. Start Streamlit in another terminal**
```bash
streamlit run app/app.py
```

## Objective

To use Machine Learning algorithms to identify customers who are likely to leave a telecom company.

