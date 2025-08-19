# src/explainability.py
import shap
import pandas as pd
import joblib

def explain_candidate(candidate_id: int, data_path="data/candidates.csv", model_path="data/processed/model.pkl"):
    """
    Explain hiring decision for a specific candidate using SHAP.
    """
    # Load dataset & model
    df = pd.read_csv(data_path)
    model = joblib.load(model_path)
    
    # Prepare features
    if "candidate_id" in df.columns:
        df = df.drop(columns=["candidate_id"])
    
    features = df.drop(columns=["hired"])
    
    if candidate_id >= len(features):
        raise IndexError(f"Candidate ID {candidate_id} not found")
    
    candidate = features.iloc[candidate_id]
    
    # SHAP explanation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(candidate.values.reshape(1, -1))
    
    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # For binary classification, take positive class
    
    # Get top features
    top_features = sorted(
        zip(features.columns, shap_values[0]),
        key=lambda x: abs(x[1]), 
        reverse=True
    )[:5]
    
    return {
        "candidate_id": candidate_id,
        "top_factors": top_features
    }
