import json
from pathlib import Path
from datetime import datetime

class ProgressTracker:
    def __init__(self, progress_file: Path):
        self.progress_file = Path(progress_file)
        self.progress_file.parent.mkdir(parents=True, exist_ok=True)
        self.state = {"created_at": datetime.now().isoformat()}
    
    def mark_complete(self, phase_name: str):
        print(f"✓ Marked {phase_name} as complete")