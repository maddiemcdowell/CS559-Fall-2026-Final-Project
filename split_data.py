"""
Create data splits (train/val/test) and few-shot learning subsets
70% train, 15% val, 15% test
Few-shot subsets created from training set with configurable budgets and seeds
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from utils import save_json


def setup_dirs():
    """Create project directories"""
    dirs = ['data', 'data/raw', 'data/processed', 'models', 'results', 'figures']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def set_random_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_filenames(preprocessed_dir='data/processed'):
    """Load filenames from preprocessed image directory"""
    img_dir = Path(preprocessed_dir) / 'images'
    if not img_dir.exists():
        return None
    
    filenames = sorted([f.stem for f in img_dir.glob('*.png')])
    return filenames


def create_main_split(filenames, train_ratio=0.7, split_seed=42):
    """
    Create train/val/test splits
    
    Args:
        filenames: list of sample names
        train_ratio: proportion for training set
        split_seed: seed for random permutation
    
    Returns:
        dict with 'train', 'val', 'test' lists
    """
    num_samples = len(filenames)
    
    rng = np.random.RandomState(split_seed)
    perm = [filenames[i] for i in rng.permutation(len(filenames))]
    
    train_size = int(num_samples * train_ratio)
    val_size = (num_samples - train_size) // 2
    
    split = {
        'train': perm[:train_size],
        'val': perm[train_size:train_size + val_size],
        'test': perm[train_size + val_size:]
    }
    
    return split


def create_few_shot_subsets(train_filenames, budgets, seeds):
    """
    Create few-shot learning subsets from training set
    
    Args:
        train_filenames: list of training sample names
        budgets: list of subset sizes (e.g., [35, 70, 175, 350, 700])
        seeds: list of random seeds for different sampling runs
    
    Returns:
        dict with the structure: {seed: {budget: [sample_names]}}
    """
    subsets = {}
    
    for seed in tqdm(seeds, desc="Creating few-shot subsets"):
        rng = np.random.RandomState(seed)
        order = [train_filenames[i] for i in rng.permutation(len(train_filenames))]
        
        subsets[str(seed)] = {}
        for budget in budgets:
            if budget > len(train_filenames):
                print(f"Warning: budget {budget} exceeds training set size {len(train_filenames)}")
                continue
            subsets[str(seed)][str(budget)] = order[:budget]
    
    return subsets


def main():
    parser = argparse.ArgumentParser(
        description="Create train/val/test splits and few-shot subsets")
    parser.add_argument(
        "--train",
        type=float,
        default=0.7,
        help="Training data ratio, default: 0.7"
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[35, 70, 175, 350, 700],
        help="Few-shot budget sizes, default: 35 70 175 350 700"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Random seeds for few-shot sampling, default: 0 1 2"
    )
    parser.add_argument(
        "--sfs",
        action="store_true",
        help="Skip few-shot subset creation"
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed for main train/val/test split, default: 42"
    )
    
    args = parser.parse_args()
    

    setup_dirs()
    
    print("Loading preprocessed data...")
    filenames = load_filenames()
    
    if filenames is None:
        print("Error: No preprocessed data found.")
        print("Run: python data_preprocess.py --save")
        return 1
    
    print(f"Found {len(filenames)} samples")
    
    print(f"\nCreating main split (train: {args.train:.0%})...")
    split = create_main_split(filenames, args.train, args.split_seed)
    
    print(f"  train: {len(split['train'])} samples")
    print(f"  val:   {len(split['val'])} samples")
    print(f"  test:  {len(split['test'])} samples")
    
    save_json(split, 'split.json', base_dir='results')
    print(f"Saved to results/split.json")
    
    if not args.sfs:
        print(f"\nCreating few-shot subsets:")
        print(f"  Budgets: {args.budgets}")
        print(f"  Seeds: {args.seeds}")
        
        subsets = create_few_shot_subsets(split['train'], args.budgets, args.seeds)
        
        save_json(subsets, 'subsets.json', base_dir='results')
        print(f"Saved to results/subsets.json")
        
        total = sum(len(v) for s in subsets.values() for v in s.values())
        print(f"\nCreated {total} few-shot subsets")
        for seed in sorted(subsets.keys()):
            print(f"  Seed {seed}:")
            for budget in sorted(subsets[seed].keys(), key=int):
                print(f"Budget {budget}: {len(subsets[seed][budget])} samples")

    
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""

Example commands:
    
    Filenames will be saved to the /results directory

    Creates 70% train, 15% val, 15% test splits with few-shot subsets
        python 03_split_data.py --train 0.7 --budgets 35 70 175 350 700 --seeds 0 1 2

    Creates 80% train, 10% val, 10% test splits without few-shot subsets
        python 03_split_data.py --train 0.8 --sfs

"""