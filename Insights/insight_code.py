# requirements:
# pip install pandas numpy scikit-learn xgboost shap fastapi uvicorn

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- 1. Load synthetic dataset ---
data = pd.read_csv("synthetic_patient_data.csv")

# --- 2. Feature Engineering ---

le_gender = LabelEncoder()
data['Gender_enc'] = le_gender.fit_transform(data['Gender'])

diet_map = {'Poor': 0, 'Average': 1, 'Good': 2}
data['Diet_Quality_enc'] = data['Diet_Quality'].map(diet_map)

data['Age_x_HbA1c'] = data['Age'] * data['HbA1c_percent']
data['Cholesterol_x_Exercise'] = data['Cholesterol_mg_dl'] * data['Exercise_days_per_week']

data['Cardio_Risk_Score'] = (data['BP_Systolic_mmHg'] / 120) + (data['Cholesterol_mg_dl'] / 200)

features = [
    'Age', 'Gender_enc', 'HbA1c_percent', 'Cholesterol_mg_dl',
    'BP_Systolic_mmHg', 'BP_Diastolic_mmHg', 'Exercise_days_per_week',
    'Diet_Quality_enc', 'Sleep_hours_per_night', 'Hypertension', 'Smoker',
    'Age_x_HbA1c', 'Cholesterol_x_Exercise', 'Cardio_Risk_Score'
]
target = 'Diabetes'

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

num_features = [
    'Age', 'HbA1c_percent', 'Cholesterol_mg_dl',
    'BP_Systolic_mmHg', 'BP_Diastolic_mmHg', 'Exercise_days_per_week',
    'Sleep_hours_per_night', 'Age_x_HbA1c', 'Cholesterol_x_Exercise', 'Cardio_Risk_Score'
]
cat_features = ['Gender_enc', 'Diet_Quality_enc', 'Hypertension', 'Smoker']

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_features),
    ('cat', 'passthrough', cat_features)
])

model = XGBClassifier(eval_metric='logloss')

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', model)
])

param_distributions = {
    'classifier__n_estimators': [50, 100, 150, 200],
    'classifier__max_depth': [3, 4, 5, 6, 8],
    'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
    'classifier__subsample': [0.6, 0.8, 1.0],
    'classifier__colsample_bytree': [0.6, 0.8, 1.0]
}

random_search = RandomizedSearchCV(
    pipeline, param_distributions,
    n_iter=20,
    scoring='roc_auc',
    cv=5,
    verbose=1,
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)

print(f"Best params: {random_search.best_params_}")
print(f"Best CV ROC AUC: {random_search.best_score_:.3f}")

best_model = random_search.best_estimator_

y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, y_test_pred_proba)
print(f"Test set ROC AUC: {test_auc:.3f}")

explainer = shap.Explainer(best_model.named_steps['classifier'])

def explain_patient(features_row):
    features_scaled = best_model.named_steps['preprocessor'].transform(features_row)
    shap_values = explainer(features_scaled)
    base_value = explainer.expected_value
    return shap_values, base_value

def generate_recommendations(probability, shap_values, feature_names):
    recommendations = []
    alerts = []

    if probability > 0.7:
        alerts.append("High diabetes risk detected. Please consult your healthcare provider.")
    elif probability > 0.4:
        recommendations.append("Moderate risk. Consider lifestyle changes: increase exercise, improve diet.")

    shap_dict = dict(zip(feature_names, shap_values))

    if shap_dict.get('HbA1c_percent', 0) > 0:
        recommendations.append("Control blood sugar (HbA1c) through diet.")

    if shap_dict.get('Exercise_days_per_week', 0) < 0:
        recommendations.append("Increase exercise to 3+ days per week.")

    if shap_dict.get('Cholesterol_mg_dl', 0) > 0:
        recommendations.append("Manage cholesterol levels.")

    return recommendations, alerts

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "message": "API is running"}

class PatientFeatures(BaseModel):
    Age: float
    Gender: str  # 'Male' or 'Female'
    HbA1c_percent: float
    Cholesterol_mg_dl: float
    BP_Systolic_mmHg: float
    BP_Diastolic_mmHg: float
    Exercise_days_per_week: float
    Diet_Quality: str  # 'Poor', 'Average', 'Good'
    Sleep_hours_per_night: float
    Hypertension: int  # 0 or 1
    Smoker: int       # 0 or 1

@app.post("/predict")
def predict_diabetes(patient: PatientFeatures):
    try:
        gender_enc = le_gender.transform([patient.Gender])[0]
        diet_enc = {'Poor': 0, 'Average': 1, 'Good': 2}.get(patient.Diet_Quality, 1)

        input_dict = {
            'Age': patient.Age,
            'Gender_enc': gender_enc,
            'HbA1c_percent': patient.HbA1c_percent,
            'Cholesterol_mg_dl': patient.Cholesterol_mg_dl,
            'BP_Systolic_mmHg': patient.BP_Systolic_mmHg,
            'BP_Diastolic_mmHg': patient.BP_Diastolic_mmHg,
            'Exercise_days_per_week': patient.Exercise_days_per_week,
            'Diet_Quality_enc': diet_enc,
            'Sleep_hours_per_night': patient.Sleep_hours_per_night,
            'Hypertension': patient.Hypertension,
            'Smoker': patient.Smoker,
        }

        input_dict['Age_x_HbA1c'] = input_dict['Age'] * input_dict['HbA1c_percent']
        input_dict['Cholesterol_x_Exercise'] = input_dict['Cholesterol_mg_dl'] * input_dict['Exercise_days_per_week']
        input_dict['Cardio_Risk_Score'] = (input_dict['BP_Systolic_mmHg'] / 120) + (input_dict['Cholesterol_mg_dl'] / 200)

        input_df = pd.DataFrame([input_dict])

        pred_prob = best_model.predict_proba(input_df)[:, 1][0]
        pred_label = best_model.predict(input_df)[0]

        shap_vals, base_val = explain_patient(input_df)
        shap_values = shap_vals.values[0]
        explanation = {f: float(shap_values[i]) for i, f in enumerate(features)}

        recommendations, alerts = generate_recommendations(pred_prob, shap_values, features)

        return {
            "prediction": int(pred_label),
            "probability": float(pred_prob),
            "explanation_base_value": float(base_val),
            "explanation_shap_values": explanation,
            "recommendations": recommendations,
            "alerts": alerts
        }
    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

# Run with:
# uvicorn insight_code:app --reload
