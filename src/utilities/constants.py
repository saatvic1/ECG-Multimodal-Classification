SUPERCLASS_LABELS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "STTC": "ST/T Change",
    "CD": "Conduction Disturbance",
    "HYP": "Hypertrophy",
}

SUPERCLASS_ABBREV = list(SUPERCLASS_LABELS.keys())
NUM_CLASSES = len(SUPERCLASS_ABBREV)

SUPERCLASS_TO_IDX = {abbrev: idx for idx, abbrev in enumerate(SUPERCLASS_ABBREV)}
PTBXL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NUM_LEADS = len(PTBXL_LEADS)