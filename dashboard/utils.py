import os
import numpy as np
import pandas as pd
import joblib
from scipy.stats import mode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(ROOT, "models")
PREPROC_DIR = os.path.join(ROOT, "preprocessing")
DATA_DIR = os.path.join(ROOT, "data")
CSV_DIR = os.path.join(ROOT, "csvDataset")

CLASS_NAMES_MULTI = [
    "Data_Injection",
    "Natural_Event",
    "No_Event",
    "Relay_Setting_Change",
    "Remote_Tripping_Command",
]

BINARY_CLASS_NAMES = ["Normal", "Attack"]

SCENARIO_TO_CLASS = {
    41: "No_Event",
    1: "Natural_Event", 2: "Natural_Event", 3: "Natural_Event",
    4: "Natural_Event", 5: "Natural_Event", 6: "Natural_Event",
    13: "Natural_Event", 14: "Natural_Event",
    7: "Data_Injection", 8: "Data_Injection", 9: "Data_Injection",
    10: "Data_Injection", 11: "Data_Injection", 12: "Data_Injection",
    15: "Remote_Tripping_Command", 16: "Remote_Tripping_Command",
    17: "Remote_Tripping_Command", 18: "Remote_Tripping_Command",
    19: "Remote_Tripping_Command", 20: "Remote_Tripping_Command",
    21: "Relay_Setting_Change", 22: "Relay_Setting_Change",
    23: "Relay_Setting_Change", 24: "Relay_Setting_Change",
    25: "Relay_Setting_Change", 26: "Relay_Setting_Change",
    27: "Relay_Setting_Change", 28: "Relay_Setting_Change",
    29: "Relay_Setting_Change", 30: "Relay_Setting_Change",
    35: "Relay_Setting_Change", 36: "Relay_Setting_Change",
    37: "Relay_Setting_Change", 38: "Relay_Setting_Change",
    39: "Relay_Setting_Change", 40: "Relay_Setting_Change",
}


def _check_file(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} not found: {path}")


def load_binary_model():
    model_path = os.path.join(MODELS_DIR, "xgb_binary.pkl")
    scaler_path = os.path.join(PREPROC_DIR, "scaler_binary.pkl")
    _check_file(model_path, "Binary model")
    _check_file(scaler_path, "Binary scaler")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def load_multiclass_models():
    model_paths = {
        "rf": os.path.join(MODELS_DIR, "rf_final.pkl"),
        "xgb": os.path.join(MODELS_DIR, "xgb_final.pkl"),
        "lgbm": os.path.join(MODELS_DIR, "lgbm_final.pkl"),
    }
    scaler_path = os.path.join(PREPROC_DIR, "scaler.pkl")
    indices_path = os.path.join(DATA_DIR, "selected_feature_indices.npy")
    for label, p in model_paths.items():
        _check_file(p, f"Multi model {label}")
    _check_file(scaler_path, "Multi scaler")
    _check_file(indices_path, "Feature indices")

    models = {name: joblib.load(p) for name, p in model_paths.items()}
    scaler = joblib.load(scaler_path)
    feature_indices = np.load(indices_path)
    return models, scaler, feature_indices


def predict_binary(model, scaler, df):
    required = 128
    if df.shape[1] != required:
        raise ValueError(
            f"Binary model expects {required} features, got {df.shape[1]}. "
            f"Ensure the CSV has all 128 measurement columns (no marker column)."
        )
    X = scaler.transform(df.values.astype(np.float64))
    proba = model.predict_proba(X)
    preds = model.predict(X)
    classes = [BINARY_CLASS_NAMES[p] for p in preds]
    confidences = [
        proba[i][preds[i]] for i in range(len(preds))
    ]
    return classes, confidences, proba


def predict_multiclass(models, scaler, feature_indices, df):
    required = 128
    if df.shape[1] != required:
        raise ValueError(
            f"Multiclass model expects {required} features, got {df.shape[1]}. "
            f"Ensure the CSV has all 128 measurement columns."
        )
    X = scaler.transform(df.values.astype(np.float64))
    X_sel = X[:, feature_indices]

    preds_dict = {}
    for name, model in models.items():
        preds_dict[name] = model.predict(X_sel)

    all_preds = np.array([preds_dict["rf"], preds_dict["xgb"], preds_dict["lgbm"]])
    final_preds, _ = mode(all_preds, axis=0)
    final_preds = final_preds.flatten().astype(int)

    classes = [CLASS_NAMES_MULTI[p] for p in final_preds]

    probas = {}
    for name, model in models.items():
        p = model.predict_proba(X_sel)
        probas[name] = p

    avg_probas = np.mean([probas["rf"], probas["xgb"], probas["lgbm"]], axis=0)
    confidences = [avg_probas[i][final_preds[i]] for i in range(len(final_preds))]

    return classes, confidences, avg_probas


def load_sample_data(n_rows=10):
    csv_files = sorted([
        os.path.join(CSV_DIR, f)
        for f in os.listdir(CSV_DIR)
        if f.endswith(".csv")
    ])
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {CSV_DIR}")
    sample = pd.concat(
        [pd.read_csv(f) for f in csv_files[:3]],
        ignore_index=True
    )
    marker = sample.pop("marker") if "marker" in sample.columns else None
    return sample.head(n_rows), marker.head(n_rows) if marker is not None else None
