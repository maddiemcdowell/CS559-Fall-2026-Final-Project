"""
Shared utilities: metrics, file I/O, image processing.
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Tuple


# metrics and evaluations

def dice_coefficient(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice coefficient (F1 score)."""
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    return 2.0 * intersection / (pred.sum() + target.sum() + 1e-7)


def iou(pred: np.ndarray, target: np.ndarray) -> float:
    """Intersection over Union (Jaccard index)."""
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return intersection / (union + 1e-7)


def pixel_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Pixel-level accuracy."""
    pred = pred.astype(bool)
    target = target.astype(bool)
    return np.mean(pred == target)


def sensitivity(pred: np.ndarray, target: np.ndarray) -> float:
    """Sensitivity (recall for positive class)."""
    pred = pred.astype(bool)
    target = target.astype(bool)
    tp = np.logical_and(pred, target).sum()
    fn = np.logical_and(~pred, target).sum()
    return tp / (tp + fn + 1e-7)


def specificity(pred: np.ndarray, target: np.ndarray) -> float:
    """Specificity (recall for negative class)."""
    pred = pred.astype(bool)
    target = target.astype(bool)
    tn = np.logical_and(~pred, ~target).sum()
    fp = np.logical_and(pred, ~target).sum()
    return tn / (tn + fp + 1e-7)


def compute_all_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Compute all metrics at once."""
    return {
        'dice': dice_coefficient(pred, target),
        'iou': iou(pred, target),
        'accuracy': pixel_accuracy(pred, target),
        'sensitivity': sensitivity(pred, target),
        'specificity': specificity(pred, target),
    }


# file management

def save_json(data: Dict, path: str, base_dir: str = '.'):
    """Save dictionary to JSON."""
    output_path = Path(base_dir) / path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(path: str, base_dir: str = '.') -> Dict:
    """Load JSON file."""
    with open(Path(base_dir) / path, 'r') as f:
        return json.load(f)


def save_array(array: np.ndarray, path: str, base_dir: str = '.'):
    """Save numpy array."""
    output_path = Path(base_dir) / path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, array)


def load_array(path: str, base_dir: str = '.') -> np.ndarray:
    """Load numpy array."""
    return np.load(Path(base_dir) / path)


def save_model(model, path: str, base_dir: str = '.', metadata: Dict = None):
    """Save model and metadata."""
    output_path = Path(base_dir) / path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {'model': model}
    if metadata:
        checkpoint.update(metadata)
    with open(output_path, 'wb') as f:
        pickle.dump(checkpoint, f)


def load_model(path: str, base_dir: str = '.') -> Dict:
    """Load model and metadata."""
    with open(Path(base_dir) / path, 'rb') as f:
        checkpoint = pickle.load(f)
    return checkpoint


# image processing

def normalize(image: np.ndarray) -> np.ndarray:
    """Normalize to [0, 1]."""
    return image.astype(np.float32) / 255.0


def denormalize(image: np.ndarray) -> np.ndarray:
    """Convert back to [0, 255]."""
    return (image * 255).astype(np.uint8)


def resize(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize image."""
    import cv2
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale."""
    import cv2
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image
