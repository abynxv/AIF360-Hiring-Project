# src/bias_mitigation.py
from aif360.algorithms.preprocessing import Reweighing
from aif360.metrics import BinaryLabelDatasetMetric

def apply_reweighing(dataset):
    """
    Apply reweighing bias mitigation technique.
    """
    rw = Reweighing(
        privileged_groups=[{"gender": 1}],
        unprivileged_groups=[{"gender": 0}]
    )
    
    rw.fit(dataset)
    transformed = rw.transform(dataset)
    
    # Compute post-mitigation metrics
    post_metric = BinaryLabelDatasetMetric(
        transformed,
        privileged_groups=[{"gender": 1}],
        unprivileged_groups=[{"gender": 0}]
    )
    
    return transformed, {
        "disparate_impact": post_metric.disparate_impact(),
        "mean_diff": post_metric.mean_difference()
    }