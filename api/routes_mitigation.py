# api/routes_mitigation.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import load_dataset
from bias_detection import compute_bias_metrics
from bias_mitigation import apply_reweighing

router = APIRouter()

class MitigationResponse(BaseModel):
    before_metrics: Dict[str, float]
    after_metrics: Dict[str, float]
    improvement: Dict[str, float]
    success: bool

@router.post("/mitigation/reweighing", response_model=MitigationResponse)
async def apply_reweighing_mitigation(data_path: str = "data/candidates.csv"):
    """
    Apply reweighing technique to mitigate bias in the dataset.
    """
    try:
        # Load original dataset
        dataset, df = load_dataset(data_path)
        
        # Get before metrics
        before_metrics = compute_bias_metrics(dataset)
        
        # Apply reweighing
        transformed_dataset, after_metrics = apply_reweighing(dataset)
        
        # Calculate improvement
        di_improvement = after_metrics["disparate_impact"] - before_metrics["disparate_impact"]
        md_improvement = before_metrics["mean_diff"] - after_metrics["mean_diff"]  # Reduction is improvement
        
        # Determine if mitigation was successful
        success = (after_metrics["disparate_impact"] >= 0.8 and 
                  abs(after_metrics["mean_diff"]) <= 0.1)
        
        return MitigationResponse(
            before_metrics={
                "disparate_impact": round(before_metrics["disparate_impact"], 3),
                "mean_difference": round(before_metrics["mean_diff"], 3)
            },
            after_metrics={
                "disparate_impact": round(after_metrics["disparate_impact"], 3),
                "mean_difference": round(after_metrics["mean_diff"], 3)
            },
            improvement={
                "disparate_impact_change": round(di_improvement, 3),
                "mean_difference_reduction": round(md_improvement, 3)
            },
            success=success
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error applying mitigation: {str(e)}")

@router.get("/mitigation/methods")
async def get_mitigation_methods():
    """
    Get information about available bias mitigation methods.
    """
    return {
        "available_methods": [
            {
                "name": "reweighing",
                "description": "Adjusts weights of data points to reduce bias",
                "type": "preprocessing",
                "endpoint": "/api/mitigation/reweighing"
            }
        ],
        "fairness_thresholds": {
            "disparate_impact": {
                "fair_threshold": 0.8,
                "description": "Ratio should be >= 0.8 for fairness"
            },
            "mean_difference": {
                "fair_threshold": 0.1,
                "description": "Absolute difference should be <= 0.1 for fairness"
            }
        }
    }

@router.post("/mitigation/evaluate")
async def evaluate_mitigation_effectiveness(data_path: str = "data/candidates.csv"):
    """
    Evaluate the effectiveness of bias mitigation techniques.
    """
    try:
        # Load dataset
        dataset, df = load_dataset(data_path)
        
        # Get original metrics
        original_metrics = compute_bias_metrics(dataset)
        
        # Apply mitigation
        mitigated_dataset, mitigated_metrics = apply_reweighing(dataset)
        
        # Calculate effectiveness scores
        di_before = original_metrics["disparate_impact"]
        di_after = mitigated_metrics["disparate_impact"]
        md_before = abs(original_metrics["mean_diff"])
        md_after = abs(mitigated_metrics["mean_diff"])
        
        di_improvement_percent = ((di_after - di_before) / di_before) * 100 if di_before != 0 else 0
        md_improvement_percent = ((md_before - md_after) / md_before) * 100 if md_before != 0 else 0
        
        return {
            "original_state": {
                "disparate_impact": round(di_before, 3),
                "mean_difference": round(original_metrics["mean_diff"], 3),
                "is_fair": di_before >= 0.8 and md_before <= 0.1
            },
            "mitigated_state": {
                "disparate_impact": round(di_after, 3),
                "mean_difference": round(mitigated_metrics["mean_diff"], 3),
                "is_fair": di_after >= 0.8 and md_after <= 0.1
            },
            "effectiveness": {
                "disparate_impact_improvement_percent": round(di_improvement_percent, 2),
                "mean_difference_improvement_percent": round(md_improvement_percent, 2),
                "overall_success": di_after >= 0.8 and md_after <= 0.1
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error evaluating mitigation: {str(e)}")