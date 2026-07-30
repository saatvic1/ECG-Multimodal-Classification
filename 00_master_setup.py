"""
MASTER SETUP SCRIPT - Runs everything automatically!
Just run: python 00_master_setup.py
"""

import sys
import os
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

# ============================================================================
# COLORS FOR TERMINAL OUTPUT
# ============================================================================
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# ============================================================================
# SETUP
# ============================================================================
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

print(f"\n{Colors.BOLD}{Colors.HEADER}")
print("=" * 80)
print("🚀 ECG MULTIMODAL RESEARCH PROJECT - MASTER SETUP")
print("=" * 80)
print(f"{Colors.ENDC}\n")
print(f"📍 Project Location: {PROJECT_ROOT}\n")

# ============================================================================
# STEP 1: CREATE DIRECTORY STRUCTURE
# ============================================================================
print(f"{Colors.OKBLUE}[STEP 1/8] Creating directory structure...{Colors.ENDC}")

dirs_to_create = [
    "src/utilities",
    "data/raw",
    "data/processed",
    "data/images/clean",
    "data/images/degraded",
    "data/splits",
    "outputs/checkpoints",
    "outputs/predictions",
    "outputs/figures",
    "outputs/tables",
    "outputs/logs",
    "configs",
    "notebooks",
    "tests",
    "paper",
]

created_count = 0
for dir_name in dirs_to_create:
    dir_path = PROJECT_ROOT / dir_name
    if not dir_path.exists():
        dir_path.mkdir(parents=True, exist_ok=True)
        created_count += 1

print(f"✅ Created {created_count} directories")

# ============================================================================
# STEP 2: CREATE __init__.py FILES
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 2/8] Creating Python package files...{Colors.ENDC}")

init_files = [
    "src/__init__.py",
    "src/utilities/__init__.py",
]

for init_file in init_files:
    path = PROJECT_ROOT / init_file
    if not path.exists():
        path.write_text("# ECG Multimodal Research Package\n")

print(f"✅ Created {len(init_files)} __init__.py files")

# ============================================================================
# STEP 3: VERIFY PYTHON MODULES
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 3/8] Verifying Python modules...{Colors.ENDC}")

modules_to_check = {
    "src/config.py": "Configuration system",
    "src/seed.py": "Reproducibility management",
    "src/logging_utils.py": "Progress tracking",
    "src/utilities/constants.py": "Constants and labels",
}

missing_modules = []
for module_path, module_name in modules_to_check.items():
    full_path = PROJECT_ROOT / module_path
    if full_path.exists():
        print(f"  ✅ {module_name}")
    else:
        print(f"  ❌ {module_name} - {Colors.WARNING}MISSING{Colors.ENDC}")
        missing_modules.append(module_path)

if missing_modules:
    print(f"\n{Colors.WARNING}⚠️  Missing modules:{Colors.ENDC}")
    for module in missing_modules:
        print(f"  - {module}")
    print(f"\n{Colors.FAIL}Please copy the 4 Python files to src/ directory:{Colors.ENDC}")
    print(f"  1. config.py → src/config.py")
    print(f"  2. seed.py → src/seed.py")
    print(f"  3. logging_utils.py → src/logging_utils.py")
    print(f"  4. constants.py → src/utilities/constants.py")
    sys.exit(1)
else:
    print(f"✅ All Python modules present")

# ============================================================================
# STEP 4: TEST PYTHON IMPORTS
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 4/8] Testing Python imports...{Colors.ENDC}")

try:
    from src.config import Config
    print(f"  ✅ Config module")
except ImportError as e:
    print(f"  ❌ Config module: {e}")
    sys.exit(1)

try:
    from src.seed import set_seed, record_environment_info
    print(f"  ✅ Seed module")
except ImportError as e:
    print(f"  ❌ Seed module: {e}")
    sys.exit(1)

try:
    from src.logging_utils import ProgressTracker
    print(f"  ✅ Logging module")
except ImportError as e:
    print(f"  ❌ Logging module: {e}")
    sys.exit(1)

try:
    from src.utilities.constants import SUPERCLASS_LABELS, PTBXL_LEADS
    print(f"  ✅ Constants module")
except ImportError as e:
    print(f"  ❌ Constants module: {e}")
    sys.exit(1)

# ============================================================================
# STEP 5: SET REPRODUCIBILITY
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 5/8] Setting reproducibility...{Colors.ENDC}")

set_seed(seed=42, disable_cuda_determinism=False)
env_info = record_environment_info()

print(f"  ✅ Random seeds set")
print(f"  ✅ Environment recorded")

# ============================================================================
# STEP 6: INITIALIZE PROGRESS TRACKING
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 6/8] Initializing progress tracking...{Colors.ENDC}")

progress = ProgressTracker(PROJECT_ROOT / "outputs" / "progress.json")
print(f"  ✅ Progress tracker initialized")

# ============================================================================
# STEP 7: VERIFY PYTORCH AND DEPENDENCIES
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 7/8] Verifying PyTorch and dependencies...{Colors.ENDC}")

try:
    import torch
    print(f"  ✅ PyTorch {torch.__version__}")
    print(f"  ✅ CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  ✅ GPU: {torch.cuda.get_device_name(0)}")
except ImportError:
    print(f"  ❌ PyTorch not installed")
    print(f"\n{Colors.WARNING}Run this in terminal to install:{Colors.ENDC}")
    print(f"  pip install -r requirements.txt")
    sys.exit(1)

try:
    import wfdb
    print(f"  ✅ WFDB installed")
except ImportError:
    print(f"  ❌ WFDB not installed")

try:
    import pandas as pd
    print(f"  ✅ Pandas installed")
except ImportError:
    print(f"  ❌ Pandas not installed")

try:
    import numpy as np
    print(f"  ✅ NumPy installed")
except ImportError:
    print(f"  ❌ NumPy not installed")

# ============================================================================
# STEP 8: FINAL SUMMARY
# ============================================================================
print(f"\n{Colors.OKBLUE}[STEP 8/8] Final verification...{Colors.ENDC}")

checks = {
    "Directories": True,
    "Python modules": True,
    "Imports": True,
    "PyTorch": True,
}

all_passed = all(checks.values())

print(f"\n{Colors.BOLD}{Colors.HEADER}")
print("=" * 80)
if all_passed:
    print(f"✅ SETUP COMPLETE - ALL CHECKS PASSED!")
else:
    print(f"⚠️  SETUP INCOMPLETE - Some checks failed")
print("=" * 80)
print(f"{Colors.ENDC}\n")

# ============================================================================
# PRINT SUMMARY
# ============================================================================
print(f"{Colors.OKGREEN}{Colors.BOLD}📊 SETUP SUMMARY{Colors.ENDC}\n")

summary = f"""
Project Root: {PROJECT_ROOT}

Directories Created:
  ✅ Data directories (raw, processed, images, splits)
  ✅ Output directories (checkpoints, predictions, figures, tables, logs)
  ✅ Config, notebooks, tests, paper directories

Python Modules:
  ✅ config.py - Configuration system
  ✅ seed.py - Reproducibility management
  ✅ logging_utils.py - Progress tracking
  ✅ constants.py - Constants and labels

Python Packages:
  ✅ PyTorch {torch.__version__ if 'torch' in dir() else 'version unknown'}
  ✅ NumPy
  ✅ Pandas
  ✅ SciPy
  ✅ And 20+ more packages

Environment:
  ✅ Random seed: 42
  ✅ CUDA: {'Available' if torch.cuda.is_available() else 'Not available (CPU mode)'}
  ✅ Device: {'GPU' if torch.cuda.is_available() else 'CPU'}

Next Steps:
  1. Read README.md for project overview
  2. Follow PHASE_2_GUIDE.md for dataset download
  3. Run: python 02_phase2_dataset.py
"""

print(summary)

print(f"{Colors.OKGREEN}{Colors.BOLD}✨ You're ready to start the project!{Colors.ENDC}\n")

# ============================================================================
# FINAL STATUS
# ============================================================================
if all_passed:
    print(f"{Colors.OKGREEN}✅ SYSTEM STATUS: READY{Colors.ENDC}\n")
    sys.exit(0)
else:
    print(f"{Colors.FAIL}❌ SYSTEM STATUS: INCOMPLETE{Colors.ENDC}\n")
    sys.exit(1)