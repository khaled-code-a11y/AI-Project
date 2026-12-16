"""
Use the trained model on one patient (or a CSV of patients).

Run:
    python predict.py                  -> choose example patient or terminal input
    python predict.py new_cases.csv    -> predictions for every row in that CSV
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("outputs/model_combined.joblib")

# A made-up patient, just to show the model answering.
EXAMPLE = {
    "Pregnancies": 2,
    "Glucose": 138,
    "BloodPressure": 74,
    "SkinThickness": 30,
    "Insulin": 130,
    "BMI": 34.5,
    "DiabetesPedigreeFunction": 0.55,
    "Age": 34,
}

INTEGER_FEATURES = {"Pregnancies", "SkinThickness", "Insulin", "Age"}
PROMPTS = {
    "Pregnancies": "Number of pregnancies",
    "Glucose": "Glucose level",
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin thickness",
    "Insulin": "Insulin level",
    "BMI": "Body mass index (BMI)",
    "DiabetesPedigreeFunction": "Diabetes pedigree function",
    "Age": "Age in years",
}


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit(
            "Model not found. Run the notebook first (project.ipynb -> Run All)."
        )
    return joblib.load(MODEL_PATH)


def predict_frame(bundle, frame: pd.DataFrame) -> pd.DataFrame:
    features = bundle["features"]
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise SystemExit("Missing columns: " + ", ".join(missing))
    scaled = bundle["scaler"].transform(frame[features])
    proba = bundle["model"].predict_proba(scaled)[:, 1]
    out = frame.copy()
    out["diabetes_probability"] = proba.round(4)
    out["prediction"] = (proba >= 0.5).astype(int)
    return out


def read_patient() -> dict:
    print("Enter the patient's values. Type one number for each question.")
    patient = {}
    for feature in EXAMPLE:
        while True:
            raw = input(PROMPTS[feature] + ": ").strip()
            try:
                value = float(raw)
            except ValueError:
                print("Please enter a number.")
                continue
            if feature in INTEGER_FEATURES and not value.is_integer():
                print("Please enter a whole number for this field.")
                continue
            patient[feature] = int(value) if feature in INTEGER_FEATURES else value
            break
    return patient


def main() -> None:
    bundle = load_model()
    if len(sys.argv) > 1:
        frame = pd.read_csv(sys.argv[1])
        print(predict_frame(bundle, frame).to_string(index=False))
        return

    print("Choose a prediction input:")
    print("1) Use the ready-made example")
    print("2) Enter patient values in the terminal")
    choice = input("Choice (1 or 2): ").strip()
    if choice == "1":
        patient = EXAMPLE.copy()
    elif choice == "2":
        patient = read_patient()
    else:
        raise SystemExit("Invalid choice. Run the script again and enter 1 or 2.")

    frame = pd.DataFrame([patient], columns=bundle["features"])
    result = predict_frame(bundle, frame)
    p = float(result["diabetes_probability"].iloc[0])
    print("Patient:", patient)
    print("Probability of diabetes: {:.1%}".format(p))
    print("Prediction:", "diabetes" if p >= 0.5 else "no diabetes")


if __name__ == "__main__":
    main()
