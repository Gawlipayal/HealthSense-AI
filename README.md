# 🩺 HealthSense AI

HealthSense AI is a healthcare prediction web application built using Python and Streamlit. It helps users explore health-related predictions for diabetes, heart disease, and blood pressure using machine learning models.

## Features

- Diabetes prediction
- Heart disease prediction
- Blood pressure prediction
- Health recommendations
- Interactive Streamlit interface
- Hospital location assistance

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- XGBoost
- Scikit-learn
- Folium
- Geopy

## Project Structure

```text
HealthSense-AI/
│
├── app.py
├── README.md
├── .gitignore
│
├── Diabetes_data.csv
├── Heart_Disease_data.csv
└── Blood_Pressure_data.csv
```

**Note:** Dataset CSV files are not included in this GitHub repository. Add the required datasets to the project folder locally before running the application.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Gawlipayal/HealthSense-AI.git
```

2. Navigate to the project folder:

```bash
cd HealthSense-AI
```

3. Install the required packages:

```bash
pip install streamlit pandas numpy xgboost scikit-learn folium streamlit-folium geopy
```

4. Add the required CSV datasets to the project folder.

5. Run the application:

```bash
python -m streamlit run app.py
```

## Disclaimer

This application is developed for educational and demonstration purposes only. Predictions are not medical diagnoses. Please consult a qualified healthcare professional for medical advice.