import joblib
import pandas as pd

# Model load karo
model = joblib.load("models/house_price_model.pkl")

# Sample input
sample = pd.DataFrame({
    "MedInc": [8.3252],
    "HouseAge": [41.0],
    "AveRooms": [6.98],
    "AveBedrms": [1.02],
    "Population": [322],
    "AveOccup": [2.55],
    "Latitude": [37.88],
    "Longitude": [-122.23]
})

prediction = model.predict(sample)

print("Predicted House Price:", prediction[0])