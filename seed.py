"""
Reproducibility utilities for setting and managing random seeds.
Ensures consistent results across Python, NumPy, PyTorch, and CUDA.
"""

import os
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any
import json
from datetime import datetime


def set_seed(seed: int, disable_cuda_determinism: bool = False) -> None:
    """
    Set random seed for all libraries to ensure reproducibility.
    
    Args:
        seed: Integer seed value
        disable_cuda_determinism: If True, allows faster but non-deterministic CUDA operations.
                                  Set to False for reproducibility, True for speed.
    
    Note:
        Setting CUDA determinism can significantly slow down training.
        This is a trade-off between reproducibility and speed.
    """
    # Python random
    random.seed(seed)
    
    # NumPy random
    np.random.seed(seed)
    
    # PyTorch random
    torch.manual_seed(seed)
    
    # CUDA random (if available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Control cuDNN behavior
    if disable_cuda_determinism:
        # Allow non-deterministic operations (faster)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    else:
        # Force deterministic behavior (slower but reproducible)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"✓ Seed set to {seed}")
    print(f"  - Python random: seeded")
    print(f"  - NumPy random: seeded")
    print(f"  - PyTorch: seeded")
    if torch.cuda.is_available():
        print(f"  - CUDA: seeded")
        if disable_cuda_determinism:
            print(f"  - CUDA determinism: disabled (faster, non-reproducible)")
        else:
            print(f"  - CUDA determinism: enabled (reproducible, slower)")


def get_random_state() -> Dict[str, Any]:
    """
    Capture the current state of all random number generators.
    Useful for resuming from a specific random state.
    
    Returns:
        Dictionary containing random states
    """
    state = {
        "python_state": random.getstate(),
        "numpy_state": np.random.get_state(),
        "torch_state": torch.get_rng_state().cpu().numpy().tolist(),
        "timestamp": datetime.now().isoformat(),
    }
    
    if torch.cuda.is_available():
        state["cuda_state"] = torch.cuda.get_rng_state().cpu().numpy().tolist()
    
    return state


def set_random_state(state: Dict[str, Any]) -> None:
    """
    Restore random number generators to a previously captured state.
    
    Args:
        state: Dictionary of random states (from get_random_state)
    """
    if "python_state" in state:
        random.setstate(state["python_state"])
    
    if "numpy_state" in state:
        np.random.set_state(state["numpy_state"])
    
    if "torch_state" in state:
        torch.set_rng_state(torch.from_numpy(np.array(state["torch_state"])))
    
    if "cuda_state" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(torch.from_numpy(np.array(state["cuda_state"])))


def save_random_state(filepath: Path) -> None:
    """Save random state to a JSON file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    state = get_random_state()
    # Convert numpy arrays to lists for JSON serialization
    state_serializable = {}
    for key, value in state.items():
        if isinstance(value, np.ndarray):
            state_serializable[key] = value.tolist()
        elif isinstance(value, np.generic):
            state_serializable[key] = value.item()
        else:
            state_serializable[key] = value
    
    with open(filepath, "w") as f:
        json.dump(state_serializable, f, default=str)
    
    print(f"Random state saved to {filepath}")


def load_random_state(filepath: Path) -> None:
    """Load and restore random state from a JSON file."""
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Random state file not found: {filepath}")
    
    with open(filepath, "r") as f:
        state = json.load(f)
    
    # Restore states
    if "python_state" in state:
        random.setstate(tuple(state["python_state"]))
    
    if "numpy_state" in state:
        np_state = state["numpy_state"]
        # Restore numpy state tuple format
        np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), np_state[2]))
    
    if "torch_state" in state:
        torch.set_rng_state(torch.from_numpy(np.array(state["torch_state"], dtype=torch.uint8)))
    
    if "cuda_state" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(torch.from_numpy(np.array(state["cuda_state"], dtype=torch.uint8)))
    
    print(f"Random state restored from {filepath}")


def record_environment_info() -> Dict[str, Any]:
    """
    Record information about the execution environment for reproducibility.
    
    Returns:
        Dictionary with environment details
    """
    import sys
    import platform
    
    info = {
        "timestamp": datetime.now().isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
    }
    
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_properties"] = {
            "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "major_compute_capability": torch.cuda.get_device_properties(0).major,
            "minor_compute_capability": torch.cuda.get_device_properties(0).minor,
        }
    
    return info


def save_environment_info(filepath: Path) -> None:
    """Save environment information to a JSON file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    info = record_environment_info()
    
    with open(filepath, "w") as f:
        json.dump(info, f, indent=2, default=str)
    
    print(f"Environment info saved to {filepath}")
    print_environment_info(info)


def print_environment_info(info: Dict[str, Any] = None) -> None:
    """Print environment information to console."""
    if info is None:
        info = record_environment_info()
    
    print("\n" + "="*70)
    print("ENVIRONMENT INFORMATION")
    print("="*70)
    print(f"Timestamp: {info['timestamp']}")
    print(f"Platform: {info['platform']}")
    print(f"Python: {info['python_version'].split()[0]}")
    print(f"NumPy: {info['numpy_version']}")
    print(f"PyTorch: {info['torch_version']}")
    print(f"CUDA Available: {info['torch_cuda_available']}")
    
    if info["torch_cuda_available"]:
        print(f"CUDA Version: {info['cuda_version']}")
        print(f"GPU Count: {info['cuda_device_count']}")
        print(f"GPU Name: {info['cuda_device_name']}")
        if "cuda_device_properties" in info:
            props = info["cuda_device_properties"]
            print(f"GPU Memory: {props['total_memory_gb']:.1f} GB")
            print(f"Compute Capability: {props['major_compute_capability']}.{props['minor_compute_capability']}")
    
    print("="*70 + "\n")
