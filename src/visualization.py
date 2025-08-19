# src/visualization.py
import matplotlib.pyplot as plt
import os

def plot_fairness(before_metric, after_metric, save_path="data/processed/fairness.png"):
    """
    Create a comparison plot of fairness metrics before and after mitigation.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    metrics = ["Disparate Impact", "Mean Difference"]
    before = [before_metric["disparate_impact"], abs(before_metric["mean_diff"])]
    after = [after_metric["disparate_impact"], abs(after_metric["mean_diff"])]
    
    x = range(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar([i - width/2 for i in x], before, width, label="Before Mitigation", color="red", alpha=0.7)
    bars2 = ax.bar([i + width/2 for i in x], after, width, label="After Mitigation", color="green", alpha=0.7)
    
    ax.set_xlabel("Fairness Metrics")
    ax.set_ylabel("Metric Value")
    ax.set_title("Fairness Metrics: Before vs After Bias Mitigation")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom')
    
    # Add fairness threshold lines
    ax.axhline(y=0.8, color='blue', linestyle='--', alpha=0.5, label='Fair Threshold (DI ≥ 0.8)')
    ax.axhline(y=0.1, color='orange', linestyle='--', alpha=0.5, label='Fair Threshold (|MD| ≤ 0.1)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path

def create_feature_importance_plot(feature_importance, save_path="data/processed/feature_importance.png"):
    """
    Create a horizontal bar plot of feature importance.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    features = [item["feature"] for item in feature_importance]
    importance = [item["average_importance"] for item in feature_importance]
    
    plt.figure(figsize=(10, 6))
    plt.barh(features, importance, color='skyblue')
    plt.xlabel('Average SHAP Importance')
    plt.title('Global Feature Importance in Hiring Decisions')
    plt.gca().invert_