# Phase 2 Quick Reference: Dataset Download & Inspection

**Estimated Duration:** 1-2 hours  
**GPU Required:** No  
**Storage Needed:** 20 GB free in Google Drive

---

## Overview

Phase 2 involves downloading the PTB-XL dataset from PhysioNet and performing comprehensive data inspection to understand the structure, labels, and characteristics before proceeding to image generation and model training.

---

## What You Need to Know About PTB-XL

### Dataset Summary
- **Total Recordings:** 21,837 ECGs
- **Total Patients:** 18,885 unique individuals
- **Sampling Frequency:** 500 Hz (we'll downsample to 100 Hz)
- **Duration:** 10 seconds per recording
- **Leads:** 12 standard ECG leads
- **Format:** HDF5 and CSV (metadata)
- **Source:** https://physionet.org/content/ptb-xl/1.0.3/

### Five Diagnostic Superclasses

```
NORM  (Normal ECG)
MI    (Myocardial Infarction)
STTC  (ST/T Change)
CD    (Conduction Disturbance)
HYP   (Hypertrophy)
```

### Important: Multilabel Format

⚠️ **Critical:** Each ECG can have **multiple diagnoses**

Example:
- ECG #1: [NORM] (1 label)
- ECG #2: [MI, STTC] (2 labels)
- ECG #3: [CD] (1 label)

This requires **multilabel classification**, not single-label. Output will be 5 independent sigmoid probabilities, not softmax.

---

## Code Snippets for Phase 2

### 2.1 Download PTB-XL Dataset

```python
# Add to notebook Section 9: Dataset Download

import wfdb
import pandas as pd
from pathlib import Path
import os

PROJECT_ROOT = Path("/content/drive/MyDrive/ecg_multimodal_research")
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

# Set working directory
os.chdir(DATA_RAW_DIR)

# Download PTB-XL dataset
print("Downloading PTB-XL dataset from PhysioNet...")
print("This may take 10-30 minutes depending on connection speed...")

# The dataset will download to current directory
try:
    wfdb.dl_database('ptb-xl', dl_dir=str(DATA_RAW_DIR))
    print("✓ Download complete!")
except Exception as e:
    print(f"✗ Download failed: {e}")
    print("  Trying alternative approach...")
    
# Check what was downloaded
downloaded_files = list(DATA_RAW_DIR.glob("**/*"))
print(f"\n✓ Downloaded {len(downloaded_files)} files")
print(f"  Directory size: {sum(f.stat().st_size for f in DATA_RAW_DIR.glob('**/*') if f.is_file()) / 1e9:.1f} GB")
```

### 2.2 Load and Inspect Metadata

```python
# Add to notebook Section 10: Dataset Inspection

import pandas as pd
import numpy as np
from pathlib import Path

DATA_RAW_DIR = Path("/content/drive/MyDrive/ecg_multimodal_research/data/raw")

# Load metadata
print("Loading PTB-XL metadata...")
df_all = pd.read_csv(DATA_RAW_DIR / "ptbxl_database.csv")

print(f"\n{'='*70}")
print(f"DATASET OVERVIEW")
print(f"{'='*70}")
print(f"\nDataFrame shape: {df_all.shape}")
print(f"\nColumn names:\n{df_all.columns.tolist()}")
print(f"\nFirst few rows:")
print(df_all.head())

# Inspect data types
print(f"\nData types:")
print(df_all.dtypes)

# Check for missing values
print(f"\nMissing values:")
print(df_all.isnull().sum())
```

### 2.3 Parse Diagnostic Labels

```python
# Add to notebook - Label Parsing Section

import ast

# Load diagnostic mapping
ecg_label_mapping = pd.read_csv(DATA_RAW_DIR / "scp_statements.csv", index_col=0)

# Function to parse labels
def parse_multilabel(row):
    """Extract diagnostic labels from ECG."""
    if pd.isna(row):
        return []
    
    # Handle string representation of list
    if isinstance(row, str):
        try:
            labels = ast.literal_eval(row)
        except:
            return []
    else:
        labels = row if isinstance(row, list) else []
    
    return labels

# Parse for each split
splits = ['train', 'val', 'test']
all_labels = {}

for split in splits:
    split_file = DATA_RAW_DIR / f"splits" / f"{split}_fold_0.txt"
    if split_file.exists():
        # Read patient IDs
        with open(split_file) as f:
            patient_ids = [int(line.strip()) for line in f]
        
        # Get labels for this split
        split_data = df_all[df_all.index.isin(patient_ids)]
        all_labels[split] = split_data
    else:
        print(f"Note: Official split file not found for {split}, will create custom split")

print(f"\nLabels loaded for {len(all_labels)} splits")
```

### 2.4 Extract Superclass Labels

```python
# Important: Map diagnostic codes to superclasses

def get_superclass_labels(diagnostic_codes, label_mapping):
    """Map diagnostic codes to 5 superclasses."""
    superclasses = {'NORM': 0, 'MI': 0, 'STTC': 0, 'CD': 0, 'HYP': 0}
    
    for code in diagnostic_codes:
        if code in label_mapping.index:
            row = label_mapping.loc[code]
            if row['NORM']: superclasses['NORM'] = 1
            if row['MI']: superclasses['MI'] = 1
            if row['STTC']: superclasses['STTC'] = 1
            if row['CD']: superclasses['CD'] = 1
            if row['HYP']: superclasses['HYP'] = 1
    
    return superclasses

# Apply to all records
df_all['superclass_labels'] = df_all['scp_codes'].apply(
    lambda x: get_superclass_labels(parse_multilabel(x), ecg_label_mapping)
)

print("✓ Superclass labels extracted")
```

### 2.5 Generate Dataset Statistics

```python
# Add statistics section

print(f"\n{'='*70}")
print(f"DATASET STATISTICS")
print(f"{'='*70}")

# Total numbers
print(f"\nTotal Recordings: {len(df_all)}")
print(f"Total Patients: {df_all['patient_id'].nunique()}")

# Class distribution
print(f"\n{'Superclass':<15} {'Count':<10} {'Percentage':<10}")
print("-" * 35)

superclass_counts = {
    'NORM': 0, 'MI': 0, 'STTC': 0, 'CD': 0, 'HYP': 0
}

for idx, row in df_all.iterrows():
    labels = row['superclass_labels']
    for superclass, has_label in labels.items():
        if has_label:
            superclass_counts[superclass] += 1

for superclass, count in superclass_counts.items():
    pct = (count / len(df_all)) * 100
    print(f"{superclass:<15} {count:<10} {pct:>8.1f}%")

# Multilabel statistics
df_all['num_superclasses'] = df_all['superclass_labels'].apply(
    lambda x: sum(x.values())
)

print(f"\nMultilabel Statistics:")
print(f"  Single-label ECGs: {(df_all['num_superclasses'] == 1).sum()}")
print(f"  Two-label ECGs: {(df_all['num_superclasses'] == 2).sum()}")
print(f"  Three-or-more-label ECGs: {(df_all['num_superclasses'] >= 3).sum()}")
print(f"  Average labels per ECG: {df_all['num_superclasses'].mean():.2f}")

# Age and sex (if available)
if 'age' in df_all.columns:
    print(f"\nAge Statistics:")
    print(f"  Mean: {df_all['age'].mean():.1f} years")
    print(f"  Std: {df_all['age'].std():.1f} years")
    print(f"  Range: {df_all['age'].min():.0f} - {df_all['age'].max():.0f} years")

if 'sex' in df_all.columns:
    print(f"\nSex Distribution:")
    print(df_all['sex'].value_counts())
```

### 2.6 Automated Data Quality Checks

```python
# Add validation section

print(f"\n{'='*70}")
print(f"DATA QUALITY CHECKS")
print(f"{'='*70}")

# Check 1: No duplicate recordings
unique_recordings = df_all.shape[0]
if df_all.duplicated(subset=['patient_id', 'timestamp']).sum() == 0:
    print("✓ No duplicate recordings detected")
else:
    print("✗ Duplicate recordings found")

# Check 2: All required columns present
required_cols = ['patient_id', 'scp_codes', 'sex', 'age']
missing_cols = [col for col in required_cols if col not in df_all.columns]
if not missing_cols:
    print("✓ All required columns present")
else:
    print(f"✗ Missing columns: {missing_cols}")

# Check 3: No null superclass labels
null_labels = df_all['superclass_labels'].isna().sum()
if null_labels == 0:
    print("✓ No null superclass labels")
else:
    print(f"✗ Found {null_labels} null labels")

# Check 4: Balanced class representation
class_imbalance = max(superclass_counts.values()) / min(superclass_counts.values())
if class_imbalance < 10:
    print(f"✓ Acceptable class imbalance (ratio: {class_imbalance:.1f}x)")
else:
    print(f"⚠ High class imbalance detected (ratio: {class_imbalance:.1f}x)")

print(f"\n{'='*70}")
```

---

## Critical Things to Verify

### ✓ Checklist Before Proceeding to Phase 3

- [ ] Dataset downloaded successfully (~14 GB)
- [ ] Metadata CSV loads without errors
- [ ] All 5 superclasses present in data
- [ ] Multilabel records identified
- [ ] No duplicate recordings
- [ ] Age and sex distributions recorded
- [ ] Class imbalance quantified
- [ ] Leakage check plan documented
- [ ] Train/val/test split strategy documented
- [ ] Statistics saved to outputs directory

### ⚠ Common Issues

**Issue:** Download fails due to timeout
- **Solution:** Download is resumable, run again
- **Fallback:** Use development mode with 1000 samples

**Issue:** Memory error loading full dataset
- **Solution:** Load in chunks or use Dask
- **Workaround:** Switch to CSV-based processing

**Issue:** Label parsing fails
- **Solution:** Inspect actual data format first
- **Debug:** Print a few label examples

**Issue:** Superclass mapping unclear
- **Solution:** Review `scp_statements.csv` mapping file
- **Reference:** Check official PTB-XL documentation

---

## Code to Stub Out for Phase 2

These are the exact files that need to be created for Phase 2:

### `src/data/download_data.py`
```python
"""Download PTB-XL dataset from PhysioNet."""

def download_ptbxl(output_dir: Path, version: str = "1.0.3") -> Path:
    """
    Download PTB-XL dataset.
    
    Args:
        output_dir: Where to save dataset
        version: PTB-XL version
    
    Returns:
        Path to downloaded directory
    
    Ensures:
        - Resumable download on connection failure
        - Checksum verification
        - File integrity validation
    """
    pass

def verify_download(data_dir: Path) -> bool:
    """Verify all required files present and valid."""
    pass
```

### `src/data/parse_labels.py`
```python
"""Parse PTB-XL diagnostic labels to superclasses."""

def load_label_mapping(data_dir: Path) -> pd.DataFrame:
    """Load diagnostic code to superclass mapping."""
    pass

def extract_superclass_labels(diagnostic_codes: list, mapping: pd.DataFrame) -> dict:
    """Convert diagnostic codes to {NORM, MI, STTC, CD, HYP} binary."""
    pass

def validate_labels(labels: dict) -> bool:
    """Ensure labels are valid multilabel format."""
    pass
```

### `src/data/create_splits.py`
```python
"""Create patient-independent train/val/test splits."""

def create_patient_independent_splits(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    stratify: bool = True,
    seed: int = 42,
) -> tuple:
    """
    Create splits ensuring no patient appears in multiple folds.
    
    Returns:
        (train_ids, val_ids, test_ids)
    """
    pass

def verify_no_leakage(train_ids, val_ids, test_ids, patient_ids) -> bool:
    """Verify no patient in multiple folds."""
    pass
```

---

## Expected Output After Phase 2

You should have in Google Drive:
```
ecg_multimodal_research/
├── data/
│   ├── raw/
│   │   ├── ptbxl_database.csv          (21.8k rows)
│   │   ├── scp_statements.csv
│   │   ├── records/                    (~14 GB)
│   │   └── splits/
│   │
│   ├── processed/
│   │   ├── metadata_with_labels.csv    (21.8k rows, 5 superclass columns)
│   │   ├── class_distribution.json
│   │   └── data_statistics.txt
│   │
│   └── splits/
│       ├── train_patient_ids.txt
│       ├── val_patient_ids.txt
│       ├── test_patient_ids.txt
│       └── leakage_verification.json

└── outputs/
    └── logs/
        └── phase2_dataset_inspection.log
```

---

## Success Criteria for Phase 2

✅ **Dataset download complete and verified**
✅ **21,837 recordings loaded successfully**
✅ **5 superclasses extracted correctly**
✅ **Multilabel examples identified**
✅ **Patient-independent splits defined**
✅ **No data leakage confirmed**
✅ **Data statistics reported**
✅ **Ready for Phase 3: Image Generation**

---

## Next: Phase 3 Preview

After Phase 2 completes, Phase 3 will:
1. Load raw ECG waveforms from PTB-XL
2. Render each waveform as a standard 12-lead ECG image
3. Generate both clean and degraded variants
4. Create 2400×3200 pixel PNG images
5. Save metadata mapping images to recordings

---

**Phase 2 Duration:** 1-2 hours  
**No GPU Required:** Data download/inspection only  
**Storage:** 20 GB free space needed  
**Next Phase:** Image Generation & Rendering

Good luck! 🎯
