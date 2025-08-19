# api/routes_explain.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Tuple
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from explainability import explain_candidate

router = APIRouter()

class FeatureImportance(BaseModel):
    feature_name: str
    importance_score: float
    impact: str  # "positive" or "negative"

class ExplanationResponse(BaseModel):
    candidate_id: int
    top_features: List[FeatureImportance]
    prediction_confidence: float
    explanation_summary: str

@router.get("/explain/{candidate_id}", response_model=ExplanationResponse)
async def explain_hiring_decision(
    candidate_id: int, 
    data_path: str = "data/candidates.csv",
    model_path: str = "data/processed/model.pkl"
):
    """
    Explain why a candidate was hired or not hired using SHAP values.
    """
    try:
        # Get explanation from SHAP
        explanation = explain_candidate(candidate_id, data_path, model_path)
        
        # Format top features
        top_features = []
        total_impact = 0
        
        for feature_name, importance in explanation["top_factors"]:
            impact = "positive" if importance > 0 else "negative"
            top_features.append(FeatureImportance(
                feature_name=feature_name,
                importance_score=round(abs(importance), 4),
                impact=impact
            ))
            total_impact += abs(importance)
        
        # Calculate confidence (normalized total impact)
        confidence = min(total_impact / 2.0, 1.0)  # Normalize to 0-1 range
        
        # Generate summary
        most_important = top_features[0] if top_features else None
        if most_important:
            summary = f"The most influential factor was '{most_important.feature_name}' with a {most_important.impact} impact of {most_important.importance_score}."
        else:
            summary = "No significant factors identified in the hiring decision."
        
        return ExplanationResponse(
            candidate_id=candidate_id,
            top_features=top_features,
            prediction_confidence=round(confidence, 3),
            explanation_summary=summary
        )
    
    except IndexError:
        raise HTTPException(status_code=404, detail="Candidate ID not found")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model or data file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error explaining decision: {str(e)}")

@router.get("/explain/batch")
async def explain_multiple_candidates(
    candidate_ids: str,  # Comma-separated list
    data_path: str = "data/candidates.csv",
    model_path: str = "data/processed/model.pkl"
):
    """
    Explain hiring decisions for multiple candidates.
    Format candidate_ids as: "0,1,2,3"
    """
    try:
        # Parse candidate IDs
        ids = [int(id.strip()) for id in candidate_ids.split(",")]
        
        explanations = []
        for candidate_id in ids:
            try:
                explanation = explain_candidate(candidate_id, data_path, model_path)
                
                # Format for batch response
                top_features = [
                    {
                        "feature": feature_name,
                        "importance": round(importance, 4),
                        "impact": "positive" if importance > 0 else "negative"
                    }
                    for feature_name, importance in explanation["top_factors"]
                ]
                
                explanations.append({
                    "candidate_id": candidate_id,
                    "top_features": top_features[:3]  # Limit to top 3 for batch
                })
            except:
                explanations.append({
                    "candidate_id": candidate_id,
                    "error": "Could not explain this candidate"
                })
        
        return {"explanations": explanations}
    
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid candidate_ids format. Use comma-separated integers.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in batch explanation: {str(e)}")

@router.get("/explain/feature-importance")
async def get_global_feature_importance(
    data_path: str = "data/candidates.csv",
    model_path: str = "data/processed/model.pkl"
):
    """
    Get global feature importance across all candidates.
    """
    try:
        import pandas as pd
        import joblib
        import shap
        
        # Load data and model
        df = pd.read_csv(data_path)
        model = joblib.load(model_path)
        features = df.drop(columns=["hired"])
        
        # Calculate global SHAP values
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(features)
        
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # For binary classification
        
        # Calculate mean absolute SHAP values for each feature
        feature_importance = {}
        for i, feature in enumerate(features.columns):
            feature_importance[feature] = float(abs(shap_values[:, i]).mean())
        
        # Sort by importance
        sorted_features = sorted(
            feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return {
            "global_feature_importance": [
                {
                    "feature": feature,
                    "average_importance": round(importance, 4)
                }
                for feature, importance in sorted_features
            ],
            "most_important_feature": sorted_features[0][0] if sorted_features else None
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating global importance: {str(e)}")