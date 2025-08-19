# api/routes_viz.py
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import load_dataset
from bias_detection import compute_bias_metrics
from bias_mitigation import apply_reweighing
from visualization import plot_fairness

router = APIRouter()

class PlotResponse(BaseModel):
    plot_path: str
    metrics_before: Dict[str, float]
    metrics_after: Dict[str, float]

@router.post("/viz/fairness-comparison", response_model=PlotResponse)
async def create_fairness_plot(
    data_path: str = "data/candidates.csv",
    save_path: str = "data/processed/fairness_comparison.png"
):
    """
    Create a visualization comparing fairness metrics before and after mitigation.
    """
    try:
        # Load dataset
        dataset, df = load_dataset(data_path)
        
        # Get before metrics
        before_metrics = compute_bias_metrics(dataset)
        
        # Apply mitigation
        transformed_dataset, after_metrics = apply_reweighing(dataset)
        
        # Create plot
        plot_path = plot_fairness(before_metrics, after_metrics, save_path)
        
        return PlotResponse(
            plot_path=plot_path,
            metrics_before={
                "disparate_impact": round(before_metrics["disparate_impact"], 3),
                "mean_difference": round(before_metrics["mean_diff"], 3)
            },
            metrics_after={
                "disparate_impact": round(after_metrics["disparate_impact"], 3),
                "mean_difference": round(after_metrics["mean_diff"], 3)
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating fairness plot: {str(e)}")

@router.get("/viz/download/{filename}")
async def download_plot(filename: str):
    """
    Download a generated plot file.
    """
    file_path = f"data/processed/{filename}"
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Plot file not found")
    
    return FileResponse(
        path=file_path,
        media_type='image/png',
        filename=filename
    )

@router.post("/viz/distribution")
async def create_distribution_plot(
    data_path: str = "data/candidates.csv",
    save_path: str = "data/processed/distribution.png"
):
    """
    Create a plot showing the distribution of hiring outcomes by gender.
    """
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
        
        # Load data
        df = pd.read_csv(data_path)
        
        # Map gender if string
        if df["gender"].dtype == object:
            df["gender"] = df["gender"].map({"male": 1, "female": 0})
        
        # Create distribution plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Hiring rates by gender
        gender_labels = ["Female", "Male"]
        hire_rates = []
        
        for gender_val in [0, 1]:
            gender_df = df[df["gender"] == gender_val]
            hire_rate = gender_df["hired"].mean() if len(gender_df) > 0 else 0
            hire_rates.append(hire_rate)
        
        ax1.bar(gender_labels, hire_rates, color=["lightcoral", "lightblue"])
        ax1.set_title("Hiring Rates by Gender")
        ax1.set_ylabel("Hire Rate")
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for i, rate in enumerate(hire_rates):
            ax1.text(i, rate + 0.02, f"{rate:.3f}", ha='center')
        
        # Plot 2: Count distribution
        gender_counts = df["gender"].value_counts().sort_index()
        hired_counts = df[df["hired"] == 1]["gender"].value_counts().sort_index()
        
        x = range(len(gender_labels))
        width = 0.35
        
        ax2.bar([i - width/2 for i in x], [gender_counts.get(0, 0), gender_counts.get(1, 0)], 
                width, label="Total Candidates", color="lightgray")
        ax2.bar([i + width/2 for i in x], [hired_counts.get(0, 0), hired_counts.get(1, 0)], 
                width, label="Hired", color="green")
        
        ax2.set_title("Candidate Counts by Gender")
        ax2.set_ylabel("Count")
        ax2.set_xticks(x)
        ax2.set_xticklabels(gender_labels)
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return {
            "plot_path": save_path,
            "statistics": {
                "female_hire_rate": round(hire_rates[0], 3),
                "male_hire_rate": round(hire_rates[1], 3),
                "total_candidates": len(df),
                "total_hired": df["hired"].sum()
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating distribution plot: {str(e)}")

@router.get("/viz/available-plots")
async def get_available_plots():
    """
    Get information about available visualization endpoints.
    """
    return {
        "available_plots": [
            {
                "name": "Fairness Comparison",
                "endpoint": "/api/viz/fairness-comparison",
                "description": "Compare bias metrics before and after mitigation"
            },
            {
                "name": "Distribution Plot",
                "endpoint": "/api/viz/distribution",
                "description": "Show hiring distribution by gender"
            }
        ],
        "download_endpoint": "/api/viz/download/{filename}",
        "supported_formats": ["png"]
    }