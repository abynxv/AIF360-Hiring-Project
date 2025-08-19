# src/data_loader.py
import pandas as pd
from aif360.datasets import BinaryLabelDataset

def load_dataset(path: str = "data/candidates.csv"):
    """
    Loads candidate data from CSV, processes columns,
    and returns both pandas DataFrame and AIF360 BinaryLabelDataset.
    """
    # 1. Read CSV
    df = pd.read_csv(path)
    
    # 2. If gender is string, map to numeric
    if df["gender"].dtype == object:
        df["gender"] = df["gender"].map({"male": 1, "female": 0})
    
    # 3. Drop candidate_id if present
    if "candidate_id" in df.columns:
        df = df.drop(columns=["candidate_id"])
    
    # 4. Create BinaryLabelDataset
    dataset = BinaryLabelDataset(
        favorable_label=1,  # hired=1 positive
        unfavorable_label=0,  # hired=0 negative
        df=df,
        label_names=["hired"],  # prediction target
        protected_attribute_names=["gender"]  # fairness attribute
    )
    
    return dataset, df