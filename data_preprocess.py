"""
Data preprocessing for the Kvasir-SEG dataset
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

from utils import resize


def setup_dirs():
    """Setup project directories"""
    dirs = ['data', 'data/raw', 'data/processed', 'models', 'results', 'figures']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def set_seed(seed=42):
    """Set random seed"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_dataset(image_size=(352, 352)):
    """Load Kvasir-SEG dataset from local directory"""
    kvasir_path = Path('Kvasir-SEG')
    
    if not kvasir_path.exists():
        print(f"Error: Image directory not found at {kvasir_path.absolute()}")
        return None, None, None

    # path to images and masks dirs
    img_dir = kvasir_path / 'images'
    mask_dir = kvasir_path / 'masks'
    
    if not img_dir.exists() or not mask_dir.exists():
        print(f"Error: images not found in {kvasir_path}")
        return None, None, None
    
    
    img_files = sorted([f for f in img_dir.iterdir() if f.suffix.lower() in ['.jpg', '.png']])
    if not img_files:
        print(f"No images found in {img_dir}")
        return None, None, None
    
    names = [f.stem for f in img_files]
    num_samples = len(names)
    
    images = np.zeros((num_samples, image_size[0], image_size[1], 3), dtype=np.uint8)
    masks = np.zeros((num_samples, image_size[0], image_size[1]), dtype=bool)
    
    for i, img_file in tqdm(enumerate(img_files), total=len(img_files), desc="Loading"):
        img = cv2.imread(str(img_file))
        if img is None:
            print(f"Warning could not read {img_file}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images[i] = resize(img, image_size)
        
        mask_file = mask_dir / img_file.name
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Warning could not read {mask_file}")
            continue
        mask_resized = cv2.resize(mask, image_size, interpolation=cv2.INTER_NEAREST)
        masks[i] = mask_resized > 127
        
    
    return images, masks, names


def save_preprocessed_data(images, masks, names, output_dir='data/processed'):
    """Save preprocessed images and masks as individual files"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    img_dir = output_path / 'images'
    mask_dir = output_path / 'masks'
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    
    for i, name in tqdm(enumerate(names), total=len(names), desc="Saving"):
        img_file = img_dir / f"{name}.png"
        mask_file = mask_dir / f"{name}.png"
        
        cv2.imwrite(str(img_file), cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_file), (masks[i] * 255).astype(np.uint8))
    
    return img_dir, mask_dir


def main():
    parser = argparse.ArgumentParser(
        description="Load and preprocess Kvasir-SEG dataset")
    parser.add_argument(
        '-s', '--size',
        type=int, nargs="+",
        default=[352],
        help="Target image size, default: 352"
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help="Save preprocessed images and masks to data/processed/"
    )
  
    args = parser.parse_args()
    
    setup_dirs()
    set_seed(42)
    
    # parse image size
    if len(args.size) == 1:
        img_size = (args.size[0], args.size[0])
    elif len(args.size) == 2:
        img_size = tuple(args.size)
    else:
        print("Error image-size must be singular or two values")
        return 1
    
    print(f"Image size: {img_size}")
    
    # load data
    print("\nLoading dataset...")
    images, masks, names = load_dataset(img_size)
    
    if images is None:
        print("Failed to load dataset")
        return 1
    
    print(f"\nDataset loaded:")
    print(f"  Images: {images.shape}")
    print(f"  Masks: {masks.shape}")
    print(f"  Samples: {len(names)}")
    print(f"  Mean polyp area: {100 * masks.mean():.1f}%")
    
    if args.save:
        print("\nSaving preprocessed data...")
        img_dir, mask_dir = save_preprocessed_data(images, masks, names)
        print(f"  Images saved to: {img_dir}")
        print(f"  Masks saved to: {mask_dir}")
        print(f"  Total: {len(names)} files")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())



"""
Example commands:

    Loads and validates dataset with the default image size of 352:
        python data_preprocess.py

    Loads and saves preprocessed images/masks to data/processed/:
        python data_preprocess.py --save

    Loads and saves with custom image size:
        python data_preprocess.py -s 512 --save
"""

