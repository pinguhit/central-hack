import joblib
import pandas as pd

# -----------------------------
# Load Model & Feature List
# -----------------------------
model = joblib.load("model_real.pkl")
feature_names = joblib.load("model_features.pkl")

RISK_THRESHOLD = 0.85


def predict_insider_risk(input_data: dict):
    """
    Predict insider risk from input feature dictionary.
    
    Parameters:
        input_data (dict): Dictionary with required feature keys.
    
    Returns:
        dict: probability + decision
    """

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Ensure correct feature order
    input_df = input_df[feature_names]

    # Get probability for class 1 (insider)
    probability = model.predict_proba(input_df)[0][1]

    # Apply threshold
    if probability > RISK_THRESHOLD:
        decision = "Insider Risk 🚨"
    else:
        decision = "Normal Behavior ✅"

    return {
        "risk_probability": round(float(probability), 4),
        "decision": decision
    }


# -----------------------------
# Demo Usage
# -----------------------------
if __name__ == "__main__":

    sample_employee = {
        "employee_id": 999,
        "day": 95,
        "login_hour": 12,
        "files_accessed": 60,
        "sensitive_files": 20,
        "download_mb": 800,
        "usb_insertions": 5,
        "off_hour_login": 0,
        "weekend": 0
    }

    result = predict_insider_risk(sample_employee)

    print("\nPrediction Result:")
    print(result)
