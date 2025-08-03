# ============================
# DMML Project: BD Rent Prediction (Flask Version)
# ============================

from flask import Flask, render_template, request
import pandas as pd
import joblib

# ---- Load Model ----
MODEL_PATH = "bd_rent_model.joblib"
best_pipe = joblib.load(MODEL_PATH)

# ---- Flask App Setup ----
app = Flask(__name__)

# ---- Location Options ----
LOCATION_OPTIONS = ["Mirpur", "Uttara", "Dhanmondi", "Bashundhara", "Savar"]

# ---- Predict Function ----
def predict_single(location, area_sqft, bedrooms, floors,
                   attached_bathrooms, nonattached_bathrooms,
                   no_of_balcony, tiles, new_building,
                   lift_available, service_rent_incld, public_transport):

    data = pd.DataFrame([{
        "location": location,
        "area_sqft": float(area_sqft),
        "bedrooms": int(bedrooms),
        "floors": int(floors),
        "attached_bathrooms": int(attached_bathrooms),
        "nonattached_bathrooms": int(nonattached_bathrooms),
        "no_of_balcony": int(no_of_balcony),
        "tiles": tiles.lower(),
        "new_building": new_building.lower(),
        "lift_available": lift_available.lower(),
        "service_rent_incld": service_rent_incld.lower(),
        "public_transport": public_transport.lower(),
    }])

    pred = best_pipe.predict(data)[0]
    return round(pred)

# ---- Routes ----
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        form = request.form
        result = predict_single(
            form["location"], form["area_sqft"], form["bedrooms"], form["floors"],
            form["attached_bathrooms"], form["nonattached_bathrooms"],
            form["no_of_balcony"], form["tiles"], form["new_building"],
            form["lift_available"], form["service_rent_incld"], form["public_transport"]
        )
    return render_template("index.html", result=result, locations=LOCATION_OPTIONS)

# ---- Run App ----
if __name__ == "__main__":
    app.run(debug=True)