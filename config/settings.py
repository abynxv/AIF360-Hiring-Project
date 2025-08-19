import os

class Settings:
    PROJECT_NAME: str = "AIF360 Hiring Fairness API"
    DATA_PATH: str = os.path.join("data", "candidates.csv")
    PROCESSED_PATH: str = os.path.join("data", "processed")

    def __init__(self):
        os.makedirs(self.PROCESSED_PATH, exist_ok=True)

settings = Settings()