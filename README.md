# Heart Disease Prediction

A Streamlit application that predicts heart disease risk from age, sex, chest pain type, blood pressure, cholesterol, fasting blood sugar, resting ECG, and maximum heart rate.

## Project structure

- `app.py` - Streamlit web application
- `models/` - Trained KNN model, scaler, and expected feature columns
- `notebooks/heart_disease.ipynb` - Model development notebook
- `notebooks/heart.csv` - Dataset used for analysis

## Requirements

- Python 3.12 or newer
- pip

## Setup

From the project directory:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows:

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit in your browser.

## Model files

The application loads `KNN_heart.pkl`, `scaler.pkl`, and `columns.pkl` from the `models/` directory.

## Disclaimer

This application is for educational purposes only and is not a medical diagnosis tool. Consult a qualified healthcare professional for medical advice.
