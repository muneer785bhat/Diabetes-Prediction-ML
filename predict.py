
import joblib
import pandas as pd

# Load saved model
model = joblib.load("random_forest_diabetes_model.pkl")

print("Random Forest Model Loaded Successfully!")

# Collect patient information
print("\nEnter Patient Details")

pregnancies = float(input("Pregnancies: "))
glucose = float(input("Glucose: "))
blood_pressure = float(input("Blood Pressure: "))
skin_thickness = float(input("Skin Thickness: "))
insulin = float(input("Insulin: "))
bmi = float(input("BMI: "))
diabetes_pedigree = float(input("Diabetes Pedigree Function: "))
age = float(input("Age: "))

# Create DataFrame
patient_data = pd.DataFrame([{
    "Pregnancies": pregnancies,
    "Glucose": glucose,
    "BloodPressure": blood_pressure,
    "SkinThickness": skin_thickness,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": diabetes_pedigree,
    "Age": age
}])

# Make prediction
prediction = model.predict(patient_data)

# Display result
print("\n===== PREDICTION RESULT =====")

if prediction[0] == 1:
    print("Model Prediction: Diabetes Positive")
else:
    print("Model Prediction: Diabetes Negative")
