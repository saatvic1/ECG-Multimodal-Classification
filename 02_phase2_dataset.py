"""
Phase 2: Dataset Download & Inspection
Downloads PTB-XL dataset from PhysioNet
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

print("\n" + "="*80)
print("🚀 PHASE 2: DATASET DOWNLOAD & INSPECTION")
print("="*80 + "\n")

print("Step 1: Check if WFDB is installed...")
try:
    import wfdb
    print("✅ WFDB is installed\n")
except ImportError:
    print("❌ WFDB not installed")
    sys.exit(1)

print("Step 2: Preparing to download PTB-XL dataset...")
print("This will download ~14 GB of data from PhysioNet")
print("Location: data/raw/\n")

data_dir = PROJECT_ROOT / "data" / "raw"
data_dir.mkdir(parents=True, exist_ok=True)

try:
    print("Downloading PTB-XL dataset (this may take 10-30 minutes)...\n")
    wfdb.dl_database('ptb-xl', dl_dir=str(data_dir))
    print("\n✅ Download complete!\n")
except Exception as e:
    print(f"⚠️  Download issue: {e}")
    print("You can manually download from: https://physionet.org/content/ptb-xl/\n")

print("Step 3: List downloaded files...")
import os
files = os.listdir(data_dir)
print(f"✅ Found {len(files)} files/folders in data/raw/\n")

print("Step 4: Load metadata...")
try:
    import pandas as pd
    metadata_file = data_dir / "ptbxl_database.csv"
    if metadata_file.exists():
        df = pd.read_csv(metadata_file)
        print(f"✅ Loaded metadata: {df.shape[0]} recordings\n")
    else:
        print("⚠️  Metadata file not found yet")
except Exception as e:
    print(f"⚠️  Could not load metadata: {e}\n")

print("\n" + "="*80)
print("✅ PHASE 2 COMPLETE")
print("="*80 + "\n")

print("Next: Run Phase 3 to generate ECG images")
print("Command: python 03_phase3_images.py\n")
