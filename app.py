from pathlib import Path
import math
import pickle
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
BASE = Path(__file__).resolve().parent
with open(BASE / "model.pkl", "rb") as f:
    model = pickle.load(f)
with open(BASE / "encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

FIELDS = {
    'age': (0, 120, True),
    'family_income': (0, 1_000_000_000, False),
    'high_school_gpa': (0, 4, False),
    'sat_score': (400, 1600, True),
    'act_score': (1, 36, True),
    'attendance_rate': (0, 100, False),
    'ap_courses': (0, 20, True),
    'extracurricular_count': (0, 50, True),
    'leadership_positions': (0, 10, True),
    'volunteer_hours': (0, 1000, True),
    'coding_projects': (0, 1000, True),
    'social_media_hours': (0, 24, False),
    'online_certifications': (0, 100, True),
    'essay_score': (0, 100, False),
    'recommendation_score': (0, 100, False),
    'interview_score': (0, 100, False),
}

onehot = encoder.named_transformers_['cat'].named_steps['onehot']
CHOICES = dict(zip(['gender', 'state'], [c.tolist() for c in onehot.categories_]))

def makePrediction(data):
    row = {}
    for name, (low, high, integer) in FIELDS.items():
        raw = data.get(name)
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"{name} is required.")
        try:
            value = float(raw)
        except: 
            raise ValueError(f"{name} must be a number.") from None
        if isinstance(raw, bool) or  not math.isfinite(value):
            raise ValueError(f"{name} must be between {low} and {high}.")
        if integer and not value.is_integer():
            raise ValueError(f"{name} must be a whole number.")
        row[name] = value
    for name, choices in CHOICES.items():
        value = data.get(name)
        if value not in choices:
            raise ValueError(f"{name} must be one of {choices}.")
        row[name] = value
    
    frame = pd.DataFrame([row])
    encoded = encoder.transform(frame)
    classifier = model.steps[-1][1]
    prediction = int(classifier.predict(encoded)[0])
    positive = list(classifier.classes_).index(1)
    probability = float(classifier.predict_proba(encoded)[0][positive])
    return {
        'prediction': 'Admitted' if prediction == 1 else 'Not Admitted',
        'probability': probability,
    }
    
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        try:
            result = makePrediction(request.form)
            result["probability_admitted"] = result["probability"]
            return render_template("result.html", result=result)
        except ValueError as error:
            return render_template(
                "index.html",
                fields=FIELDS,
                choices=CHOICES,
                values=request.form,
                error=str(error)
            ), 400

    return render_template(
        "index.html",
        fields=FIELDS,
        choices=CHOICES,
        values={}
    )

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object with all applicant fields."), 400

    try:
        return jsonify(makePrediction(data))
    except ValueError as error:
        return jsonify(error=str(error)), 400

if __name__ == "__main__":
    app.run()