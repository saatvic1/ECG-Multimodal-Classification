import random
import numpy as np
import torch
from datetime import datetime

def set_seed(seed: int, disable_cuda_determinism: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"✓ Seed set to {seed}")

def record_environment_info():
    return {
        "timestamp": datetime.now().isoformat(),
        "torch_cuda_available": torch.cuda.is_available(),
    }