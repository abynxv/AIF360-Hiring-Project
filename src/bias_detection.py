# src/bias_detection.py
from aif360.metrics import BinaryLabelDatasetMetric

def compute_bias_metrics(dataset):
    """
    Compute bias metrics for the dataset.
    """
    metric = BinaryLabelDatasetMetric(
        dataset,
        privileged_groups=[{"gender": 1}],  # male
        unprivileged_groups=[{"gender": 0}]  # female
    )
    
    return {
        "disparate_impact": metric.disparate_impact(),
        "mean_diff": metric.mean_difference()
    }
