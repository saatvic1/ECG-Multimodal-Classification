"""
Phase 3: Generate ECG Images from WFDB Signals
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import wfdb
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.seed import set_seed
from src.utilities.constants import PTBXL_LEADS

matplotlib.use('Agg')

print("\n" + "="*80)
print("🚀 PHASE 3: GENERATE ECG IMAGES")
print("="*80 + "\n")

set_seed(42)

data_dir = PROJECT_ROOT / "data" / "raw"
metadata_file = data_dir / "ptbxl_database.csv"
images_dir = PROJECT_ROOT / "data" / "images" / "clean"
images_dir.mkdir(parents=True, exist_ok=True)

print("Step 1: Load metadata...")
df = pd.read_csv(metadata_file)
print(f"✅ Loaded {len(df)} records\n")

print("Step 2: Generate images...")
sample_size = min(50, len(df))
count = 0

for idx, row in tqdm(df.head(sample_size).iterrows(), total=sample_size):
    try:
        ecg_id = int(row['ecg_id'])
        folder = (ecg_id // 100) * 100  # Group into folders
        
        record_path = data_dir / f"records500/{folder:05d}/{ecg_id:05d}_hr"
        
        if not Path(str(record_path) + ".dat").exists():
            continue
        
        record = wfdb.rdrecord(str(record_path))
        signal = record.p_signal[::5, :]  # Downsample
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 9))
        for i, ax in enumerate(axes.flat):
            ax.plot(signal[:, i], linewidth=0.8, color='black')
            ax.set_title(PTBXL_LEADS[i], fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_xticks([])
            ax.set_yticks([])
        
        output_file = images_dir / f"{ecg_id:05d}_ecg.png"
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        plt.close()
        
        count += 1
    except:
        continue

print(f"\n✅ Generated {count} images\n")
print("="*80)
print("✅ PHASE 3 COMPLETE")
print("="*80 + "\n")
