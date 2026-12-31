import joblib
import sklearn
import numpy
import sys

print("Python:", sys.version)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", numpy.__version__)

model = joblib.load("random_forest_diabetes_model.pkl")

print("\nModel loaded successfully!")
print("Model type:", type(model))
print("Model details:", model)