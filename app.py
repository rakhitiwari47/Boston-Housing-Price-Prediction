from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("models/house_price_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    MedInc = float(request.form["MedInc"])
    HouseAge = float(request.form["HouseAge"])
    AveRooms = float(request.form["AveRooms"])
    AveBedrms = float(request.form["AveBedrms"])
    Population = float(request.form["Population"])
    AveOccup = float(request.form["AveOccup"])
    Latitude = float(request.form["Latitude"])
    Longitude = float(request.form["Longitude"])

    data = pd.DataFrame(
        [[
            MedInc,
            HouseAge,
            AveRooms,
            AveBedrms,
            Population,
            AveOccup,
            Latitude,
            Longitude
        ]],
        columns=[
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]
    )

    prediction = model.predict(data)[0]

    # Format prediction
    prediction = "{:,.2f}".format(prediction)

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)