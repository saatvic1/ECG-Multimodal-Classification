"""
Configuration management for ECG multimodal research project.
Loads, validates, and provides access to experiment hyperparameters.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml
import json
from dataclasses import dataclass, asdict
import torch


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    images_dir: str = "data/images"
    splits_dir: str = "data/splits"
    
    sampling_frequency: int = 100
    target_frequency: int = 100
    recording_length_seconds: int = 10
    
    # PTB-XL specific
    ptbxl_version: str = "1.0.3"
    superclass_label: str = "diagnostic_superclass"
    
    # Development mode
    development_mode: bool = False
    development_sample_size: int = 1000
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ImageModelConfig:
    """Image model training configuration."""
    
    architecture: str = "resnet18"  # resnet18, efficientnet_b0, convnext_tiny, vit_tiny
    pretrained: bool = True
    image_size: int = 224
    
    # Training
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    
    # Optimization
    optimizer: str = "adam"  # adam, sgd
    loss_fn: str = "bce_with_logits"  # bce_with_logits, focal_loss, weighted_bce
    
    # Scheduling
    scheduler: str = "cosine"  # cosine, step, exponential
    scheduler_patience: int = 5
    early_stopping_patience: int = 7
    
    # Augmentation
    augmentation_strength: str = "moderate"  # none, mild, moderate, strong
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    
    # Checkpointing
    checkpoint_dir: str = "outputs/checkpoints"
    save_every_n_epochs: int = 1
    keep_best_only: bool = True
    
    # Hardware
    num_workers: int = 2
    pin_memory: bool = True
    mixed_precision: bool = True
    gradient_clipping: float = 1.0
    
    # Reproducibility
    seed: int = 42
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SignalModelConfig:
    """Signal model training configuration."""
    
    architecture: str = "resnet1d"  # resnet1d, inceptiontime, lstm_cnn, transformer1d
    pretrained: bool = False
    
    # Input
    num_leads: int = 12
    num_timesteps: int = 1000  # 100 Hz * 10 seconds
    
    # Training
    batch_size: int = 64
    num_epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    
    # Optimization
    optimizer: str = "adam"
    loss_fn: str = "bce_with_logits"
    
    # Scheduling
    scheduler: str = "cosine"
    scheduler_patience: int = 5
    early_stopping_patience: int = 7
    
    # Augmentation
    augmentation_strength: str = "moderate"
    
    # Checkpointing
    checkpoint_dir: str = "outputs/checkpoints"
    keep_best_only: bool = True
    
    # Hardware
    num_workers: int = 2
    pin_memory: bool = True
    mixed_precision: bool = True
    gradient_clipping: float = 1.0
    
    # Reproducibility
    seed: int = 42
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusionModelConfig:
    """Multimodal fusion model configuration."""
    
    fusion_method: str = "concatenation"  # concatenation, gated, attention
    freeze_image_encoder: bool = False
    freeze_signal_encoder: bool = False
    unfreeze_after_n_epochs: int = 5
    
    # Architecture
    hidden_dim: int = 512
    dropout_rate: float = 0.3
    num_hidden_layers: int = 2
    
    # Training
    batch_size: int = 32
    num_epochs: int = 15
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    
    # Optimization
    optimizer: str = "adam"
    loss_fn: str = "bce_with_logits"
    scheduler: str = "cosine"
    early_stopping_patience: int = 5
    
    # Checkpointing
    checkpoint_dir: str = "outputs/checkpoints"
    keep_best_only: bool = True
    
    # Hardware
    num_workers: int = 2
    mixed_precision: bool = True
    
    # Reproducibility
    seed: int = 42
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationConfig:
    """Evaluation and metrics configuration."""
    
    # Bootstrap CI
    n_bootstrap_samples: int = 1000
    bootstrap_ci_level: float = 0.95
    
    # Threshold optimization
    threshold_search_method: str = "f1_max"  # f1_max, f2_max, youden, roc01
    
    # Calibration
    n_bins_calibration: int = 10
    
    # Subgroup analysis
    min_subgroup_size: int = 30
    
    # Statistical testing
    statistical_test: str = "paired_ttest"  # paired_ttest, paired_wilcoxon, bootstrap
    multiple_comparison_correction: str = "bonferroni"  # bonferroni, holm, fdr
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Config:
    """Main configuration class."""
    
    def __init__(
        self,
        data_config: Optional[DataConfig] = None,
        image_model_config: Optional[ImageModelConfig] = None,
        signal_model_config: Optional[SignalModelConfig] = None,
        fusion_model_config: Optional[FusionModelConfig] = None,
        evaluation_config: Optional[EvaluationConfig] = None,
        project_root: Optional[Path] = None,
    ):
        self.data = data_config or DataConfig()
        self.image_model = image_model_config or ImageModelConfig()
        self.signal_model = signal_model_config or SignalModelConfig()
        self.fusion_model = fusion_model_config or FusionModelConfig()
        self.evaluation = evaluation_config or EvaluationConfig()
        self.project_root = project_root or Path(".")
        
        # Ensure all paths are absolute
        self._resolve_paths()
    
    def _resolve_paths(self):
        """Convert all relative paths to absolute paths based on project root."""
        for field in ["raw_data_dir", "processed_data_dir", "images_dir", "splits_dir"]:
            path = getattr(self.data, field)
            if not Path(path).is_absolute():
                setattr(self.data, field, str(self.project_root / path))
        
        for config_obj in [self.image_model, self.signal_model, self.fusion_model]:
            if hasattr(config_obj, "checkpoint_dir"):
                path = config_obj.checkpoint_dir
                if not Path(path).is_absolute():
                    config_obj.checkpoint_dir = str(self.project_root / path)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert entire config to dictionary."""
        return {
            "data": self.data.to_dict(),
            "image_model": self.image_model.to_dict(),
            "signal_model": self.signal_model.to_dict(),
            "fusion_model": self.fusion_model.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }
    
    def save(self, filepath: Path) -> None:
        """Save configuration to YAML file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
        
        print(f"Configuration saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Path, project_root: Optional[Path] = None) -> "Config":
        """Load configuration from YAML file."""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        with open(filepath, "r") as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            data_config=DataConfig(**config_dict.get("data", {})),
            image_model_config=ImageModelConfig(**config_dict.get("image_model", {})),
            signal_model_config=SignalModelConfig(**config_dict.get("signal_model", {})),
            fusion_model_config=FusionModelConfig(**config_dict.get("fusion_model", {})),
            evaluation_config=EvaluationConfig(**config_dict.get("evaluation", {})),
            project_root=project_root,
        )
    
    @classmethod
    def create_default(cls, project_root: Path) -> "Config":
        """Create a default configuration."""
        return cls(project_root=project_root)


def get_device() -> torch.device:
    """Get the appropriate torch device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_config(config: Config) -> None:
    """Pretty print configuration."""
    print("\n" + "="*70)
    print("CONFIGURATION")
    print("="*70)
    
    print("\nDATA:")
    for key, value in config.data.to_dict().items():
        print(f"  {key}: {value}")
    
    print("\nIMAGE MODEL:")
    for key, value in config.image_model.to_dict().items():
        print(f"  {key}: {value}")
    
    print("\nSIGNAL MODEL:")
    for key, value in config.signal_model.to_dict().items():
        print(f"  {key}: {value}")
    
    print("\nFUSION MODEL:")
    for key, value in config.fusion_model.to_dict().items():
        print(f"  {key}: {value}")
    
    print("\nEVALUATION:")
    for key, value in config.evaluation.to_dict().items():
        print(f"  {key}: {value}")
    
    print("="*70 + "\n")
