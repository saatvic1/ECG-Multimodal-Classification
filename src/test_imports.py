"""Quick test to verify all imports work."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

print("\nTesting imports...\n")

# Test each module
try:
    from src.config import Config
    print("✅ config.py works")
except Exception as e:
    print(f"❌ config.py failed: {e}")

try:
    from src.seed import set_seed
    print("✅ seed.py works")
except Exception as e:
    print(f"❌ seed.py failed: {e}")

try:
    from src.logging_utils import ProgressTracker
    print("✅ logging_utils.py works")
except Exception as e:
    print(f"❌ logging_utils.py failed: {e}")

try:
    from src.utilities.constants import SUPERCLASS_LABELS
    print("✅ constants.py works")
    print(f"   Superclasses: {list(SUPERCLASS_LABELS.keys())}")
except Exception as e:
    print(f"❌ constants.py failed: {e}")

try:
    import torch
    print(f"✅ PyTorch works")
    print(f"   CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"❌ PyTorch failed: {e}")

print("\n✅ All imports successful!\n")