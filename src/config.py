from dataclasses import dataclass
from typing import Any, Dict

@dataclass
class DataConfig:
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    
@dataclass
class ImageModelConfig:
    batch_size: int = 32
    learning_rate: float = 1e-4

class Config:
    def __init__(self):
        self.data = DataConfig()
        self.image_model = ImageModelConfig()