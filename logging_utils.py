"""
Logging and progress tracking utilities for the ECG research project.
Provides structured logging, progress file management, and experiment tracking.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import json
from datetime import datetime
import csv
from io import StringIO


class ProgressTracker:
    """
    Track experiment progress across Colab sessions.
    Saves state to JSON for resumption after disconnections.
    """
    
    def __init__(self, progress_file: Path):
        """
        Initialize progress tracker.
        
        Args:
            progress_file: Path to progress JSON file
        """
        self.progress_file = Path(progress_file)
        self.progress_file.parent.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()
    
    def _load_state(self) -> Dict[str, Any]:
        """Load existing progress state or create new."""
        if self.progress_file.exists():
            with open(self.progress_file, "r") as f:
                return json.load(f)
        
        return {
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "phases": {
                "phase_1_environment": False,
                "phase_2_data_download": False,
                "phase_3_dataset_inspection": False,
                "phase_4_label_preparation": False,
                "phase_5_patient_splitting": False,
                "phase_6_image_generation": False,
                "phase_7_image_validation": False,
                "phase_8_image_model_training": False,
                "phase_9_signal_model_training": False,
                "phase_10_fusion_model_training": False,
                "phase_11_evaluation": False,
                "phase_12_robustness_testing": False,
                "phase_13_explainability": False,
                "phase_14_subgroup_analysis": False,
                "phase_15_paper_generation": False,
            },
            "errors": [],
            "notes": [],
        }
    
    def _save_state(self) -> None:
        """Persist progress state to disk."""
        self.state["last_updated"] = datetime.now().isoformat()
        with open(self.progress_file, "w") as f:
            json.dump(self.state, f, indent=2, default=str)
    
    def mark_complete(self, phase_name: str) -> None:
        """
        Mark a phase as complete.
        
        Args:
            phase_name: Name of the phase (e.g., 'phase_2_data_download')
        """
        if phase_name in self.state["phases"]:
            self.state["phases"][phase_name] = True
            self._save_state()
            print(f"✓ Marked {phase_name} as complete")
        else:
            print(f"✗ Unknown phase: {phase_name}")
    
    def mark_incomplete(self, phase_name: str) -> None:
        """Mark a phase as incomplete."""
        if phase_name in self.state["phases"]:
            self.state["phases"][phase_name] = False
            self._save_state()
            print(f"✗ Marked {phase_name} as incomplete")
    
    def is_complete(self, phase_name: str) -> bool:
        """Check if a phase is complete."""
        return self.state["phases"].get(phase_name, False)
    
    def get_completed_phases(self) -> list:
        """Get list of completed phases."""
        return [p for p, done in self.state["phases"].items() if done]
    
    def get_pending_phases(self) -> list:
        """Get list of pending phases."""
        return [p for p, done in self.state["phases"].items() if not done]
    
    def add_error(self, phase: str, error_msg: str) -> None:
        """Record an error."""
        self.state["errors"].append({
            "timestamp": datetime.now().isoformat(),
            "phase": phase,
            "error": error_msg,
        })
        self._save_state()
    
    def add_note(self, note: str) -> None:
        """Add a note."""
        self.state["notes"].append({
            "timestamp": datetime.now().isoformat(),
            "note": note,
        })
        self._save_state()
    
    def get_summary(self) -> str:
        """Get a summary of progress."""
        completed = len(self.get_completed_phases())
        total = len(self.state["phases"])
        pending = self.get_pending_phases()
        
        summary = f"\n{'='*70}\n"
        summary += f"PROGRESS SUMMARY: {completed}/{total} phases complete\n"
        summary += f"{'='*70}\n"
        
        if pending:
            summary += "\nPENDING PHASES:\n"
            for phase in pending[:5]:
                summary += f"  - {phase}\n"
            if len(pending) > 5:
                summary += f"  ... and {len(pending) - 5} more\n"
        
        if self.state["errors"]:
            summary += "\nRECENT ERRORS:\n"
            for error in self.state["errors"][-3:]:
                summary += f"  [{error['phase']}] {error['error']}\n"
        
        summary += f"{'='*70}\n"
        return summary
    
    def print_summary(self) -> None:
        """Print progress summary to console."""
        print(self.get_summary())


class CSVLogger:
    """
    Log metrics to CSV file with automatic flushing.
    Useful for tracking training metrics across Colab disconnections.
    """
    
    def __init__(self, log_file: Path, fieldnames: list):
        """
        Initialize CSV logger.
        
        Args:
            log_file: Path to CSV file
            fieldnames: List of column names
        """
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        self.file_exists = self.log_file.exists()
    
    def log(self, row: Dict[str, Any]) -> None:
        """
        Log a row to CSV.
        
        Args:
            row: Dictionary with keys matching fieldnames
        """
        with open(self.log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            
            if not self.file_exists:
                writer.writeheader()
                self.file_exists = True
            
            writer.writerow(row)
            f.flush()


class ExperimentLogger:
    """
    Main logger for the research project.
    Combines standard logging with experiment-specific tracking.
    """
    
    def __init__(
        self,
        name: str,
        log_dir: Path,
        level: int = logging.INFO,
    ):
        """
        Initialize experiment logger.
        
        Args:
            name: Logger name
            log_dir: Directory for log files
            level: Logging level
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # File handler
        log_file = log_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        # Formatter
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def info(self, msg: str) -> None:
        """Log info message."""
        self.logger.info(msg)
    
    def warning(self, msg: str) -> None:
        """Log warning message."""
        self.logger.warning(msg)
    
    def error(self, msg: str) -> None:
        """Log error message."""
        self.logger.error(msg)
    
    def debug(self, msg: str) -> None:
        """Log debug message."""
        self.logger.debug(msg)


def setup_logging(
    project_root: Path,
    log_level: int = logging.INFO,
) -> tuple:
    """
    Set up logging for the entire project.
    
    Args:
        project_root: Root directory of project
        log_level: Logging level
    
    Returns:
        Tuple of (progress_tracker, experiment_logger)
    """
    log_dir = project_root / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Progress tracker
    progress_file = project_root / "outputs" / "progress.json"
    progress = ProgressTracker(progress_file)
    
    # Experiment logger
    logger = ExperimentLogger(
        name="ecg_research",
        log_dir=log_dir,
        level=log_level,
    )
    
    return progress, logger


def create_metrics_logger(
    metric_file: Path,
    metric_names: list,
) -> CSVLogger:
    """Create a CSV logger for training metrics."""
    return CSVLogger(metric_file, ["epoch"] + metric_names)
