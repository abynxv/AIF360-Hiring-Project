# api/routes_bias.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import load_dataset
from bias_detection import compute_bias_metrics

router = APIRouter()

class BiasResponse(BaseModel):
    disparate_impact: float
    mean_difference: float
    interpretation: Dict[str, str]

@router.get("/bias/detect", response_model=BiasResponse)
async def detect_bias(data_path: str = "data/candidates.csv"):
    """
    Detect bias in the hiring dataset using disparate impact and mean difference metrics.
    """
    try:
        # Load dataset
        dataset, df = load_dataset(data_path)
        
        # Compute bias metrics
        metrics = compute_bias_metrics(dataset)
        
        # Interpret results
        interpretation = {
            "disparate_impact": "Fair" if metrics["disparate_impact"] >= 0.8 else "Biased",
            "mean_difference": "Fair" if abs(metrics["mean_diff"]) <= 0.1 else "Biased"
        }
        
        return BiasResponse(
            disparate_impact=metrics["disparate_impact"],
            mean_difference=metrics["mean_diff"],
            interpretation=interpretation
        )
    
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error detecting bias: {str(e)}")

@router.get("/bias/summary")
async def bias_summary(data_path: str = "data/candidates.csv"):
    """
    Get a summary of bias detection results with detailed explanations.
    """
    try:
        dataset, df = load_dataset(data_path)
        metrics = compute_bias_metrics(dataset)
        
        # Calculate additional statistics
        total_candidates = len(df)
        male_hired = len(df[(df["gender"] == 1) & (df["hired"] == 1)])
        female_hired = len(df[(df["gender"] == 0) & (df["hired"] == 1)])
        male_total = len(df[df["gender"] == 1])
        female_total = len(df[df["gender"] == 0])
        
        male_hire_rate = male_hired / male_total if male_total > 0 else 0
        female_hire_rate = female_hired / female_total if female_total > 0 else 0
        
        return {
            "dataset_summary": {
                "total_candidates": total_candidates,
                "male_candidates": male_total,
                "female_candidates": female_total,
                "male_hired": male_hired,
                "female_hired": female_hired,
                "male_hire_rate": round(male_hire_rate, 3),
                "female_hire_rate": round(female_hire_rate, 3)
            },
            "bias_metrics": {
                "disparate_impact": round(metrics["disparate_impact"], 3),
                "mean_difference": round(metrics["mean_diff"], 3)
            },
            "assessment": {
            "disparate_impact_fair": bool(metrics["disparate_impact"] >= 0.8),
            "mean_difference_fair": bool(abs(metrics["mean_diff"]) <= 0.1),
            "overall_fair": bool(metrics["disparate_impact"] >= 0.8 and abs(metrics["mean_diff"]) <= 0.1)
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating bias summary: {str(e)}")