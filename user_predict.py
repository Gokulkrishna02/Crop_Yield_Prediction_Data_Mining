import joblib
import pandas as pd

# Load the saved crop yield model
model = joblib.load("gradient_boosting_model.pkl")

print("🌱 Enter crop details for yield prediction:")

Crop = int(input("Crop (encoded as number, e.g., 0,1,2...): "))
Crop_Year = int(input("Crop Year (e.g., 1997): "))
Season = int(input("Season (encoded as number, e.g., 0,1,2...): "))
State = int(input("State (encoded as number, e.g., 0,1,2...): "))
Annual_Rainfall = float(input("Annual Rainfall (normalized value): "))
Yield_per_Area = float(input("Yield per Area (normalized value): "))
Yield_per_Fertilizer = float(input("Yield per Fertilizer (normalized value): "))
Rainfall_Deviation = float(input("Rainfall Deviation (normalized value): "))

# Ensure correct column order
features = [
    Crop,
    Crop_Year,
    Season,
    State,
    Annual_Rainfall,
    Yield_per_Area,
    Yield_per_Fertilizer,
    Rainfall_Deviation
]

columns = [
    "Crop",
    "Crop_Year",
    "Season",
    "State",
    "Annual_Rainfall",
    "Yield_per_Area",
    "Yield_per_Fertilizer",
    "Rainfall_Deviation"
]

user_input = pd.DataFrame([features], columns=columns)

print("\n📝 Your input features:")
print(user_input)

# Predict
predicted_yield = model.predict(user_input)[0]
print(f"\n🌾 Predicted Crop Yield: {predicted_yield:.6f}")
