"""
Run baseline segmentation methods: Otsu, GrabCut, SAM, MedSAM
Requires: preprocessed data, splits
"""

import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import compute_all_metrics

try:
    import torch
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False


def load_split(split_file='results/split.json'):
    """Load train/val/test split"""
    with open(split_file) as f:
        return json.load(f)


def load_preprocessed(preprocessed_dir='data/processed'):
    """Load preprocessed images and masks"""
    img_dir = Path(preprocessed_dir) / 'images'
    mask_dir = Path(preprocessed_dir) / 'masks'
    
    if not img_dir.exists() or not mask_dir.exists():
        return None, None, None
    
    images, masks = {}, {}
    for img_path in sorted(img_dir.glob('*.png')):
        name = img_path.stem
        img = cv2.imread(str(img_path))
        images[name] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(str(mask_dir / f'{name}.png'), cv2.IMREAD_GRAYSCALE)
        masks[name] = (mask > 127).astype(bool)
    
    return images, masks, list(images.keys())


def save_results(method_name, names, preds, times, masks, results_dir='results'):
    """Save baseline results to CSV and NPZ"""
    rows = []
    for name, pred, t in zip(names, preds, times):
        metrics = compute_all_metrics(pred, masks[name])
        metrics['name'] = name
        metrics['time_ms'] = t * 1000
        rows.append(metrics)
    
    df = pd.DataFrame(rows)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(results_dir) / f'{method_name}.csv', index=False)
    np.savez_compressed(Path(results_dir) / f'{method_name}.npz', 
                        names=np.array(names), preds=np.array(preds, dtype=bool))
    
    return df


def load_sam_predictor(model_type='vit_b', model_path='models/sam_vit_b_01ec64.pth'):
    """Load SAM or MedSAM predictor"""
    if not SAM_AVAILABLE:
        return None
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sam = sam_model_registry[model_type](checkpoint=None)
        state_dict = torch.load(str(model_path), map_location=device)
        sam.load_state_dict(state_dict)
        sam.to(device)
        return SamPredictor(sam)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def run_method(method_name, images, masks, test_names, prompts, **kwargs):
    """Generic baseline runner"""
    if method_name == 'otsu':
        return run_otsu(images, masks, test_names)
    elif method_name == 'grabcut':
        return run_grabcut(images, masks, test_names, prompts)
    elif method_name in ['sam', 'sam_1pt', 'sam_3pt']:
        return run_sam(images, masks, test_names, prompts, method_name)
    elif method_name == 'medsam':
        return run_medsam(images, masks, test_names, prompts)
    return None


def run_otsu(images, masks, test_names, results_dir='results'):
    """Run Otsu thresholding baseline"""
    print("Running Otsu...")
    preds, times = [], []
    
    for name in tqdm(test_names, desc="Otsu"):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(images[name], cv2.COLOR_RGB2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(gray_blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        preds.append(thresh.astype(bool))
        times.append(time.perf_counter() - t0)
    
    df = save_results('otsu', test_names, preds, times, masks, results_dir)
    print(f"Otsu: Dice {df.dice.mean():.4f} ± {df.dice.std():.4f} | "
          f"IoU {df.iou.mean():.4f} | {df.time_ms.mean():.1f} ms/img")
    return df


def run_grabcut(images, masks, test_names, prompts, results_dir='results'):
    """Run GrabCut baseline"""
    if not prompts:
        print("Warning: No prompts for GrabCut, skipping")
        return None
    
    print("Running GrabCut...")
    preds, times = [], []
    
    for name in tqdm(test_names, desc="GrabCut"):
        if name not in prompts:
            continue
        
        t0 = time.perf_counter()
        img = images[name]
        x0, y0, x1, y1 = prompts[name]['box']
        
        mask = np.zeros(img.shape[:2], np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        
        try:
            cv2.grabCut(np.ascontiguousarray(img[:, :, ::-1]), mask,
                       (x0, y0, x1 - x0 + 1, y1 - y0 + 1), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
            pred = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(bool)
        except cv2.error:
            pred = np.zeros(img.shape[:2], bool)
            pred[y0:y1 + 1, x0:x1 + 1] = True
        
        preds.append(pred)
        times.append(time.perf_counter() - t0)
    
    df = save_results('grabcut', test_names, preds, times, masks, results_dir)
    print(f"GrabCut: Dice {df.dice.mean():.4f} ± {df.dice.std():.4f} | "
          f"IoU {df.iou.mean():.4f} | {df.time_ms.mean():.1f} ms/img")
    return df


def run_sam(images, masks, test_names, prompts, variant='sam', results_dir='results'):
    """Run SAM with box or point prompts"""
    if not SAM_AVAILABLE or not prompts:
        print(f"Warning: SAM not available or no prompts, skipping {variant}")
        return None
    
    predictor = load_sam_predictor()
    if not predictor:
        return None
    
    prompt_type = {'sam': 'box', 'sam_1pt': 'points_1', 'sam_3pt': 'points_3'}[variant]
    desc = f"SAM ({prompt_type})"
    print(f"Running {desc}...")
    
    preds, times = [], []
    for name in tqdm(test_names, desc=desc):
        if name not in prompts:
            continue
        
        t0 = time.perf_counter()
        img = images[name].astype(np.uint8) if images[name].dtype != np.uint8 else images[name]
        predictor.set_image(img)
        
        if prompt_type == 'box':
            x0, y0, x1, y1 = prompts[name]['box']
            masks_sam, _, _ = predictor.predict(box=np.array([x0, y0, x1, y1]), multimask_output=False)
        else:
            points = np.array(prompts[name][prompt_type], dtype=np.float32)
            masks_sam, _, _ = predictor.predict(point_coords=points, 
                                                point_labels=np.ones(len(points)), multimask_output=False)
        
        preds.append(masks_sam[0])
        times.append(time.perf_counter() - t0)
    
    method_key = f'sam_{prompt_type}' if prompt_type != 'box' else 'sam_box'
    df = save_results(method_key, test_names, preds, times, masks, results_dir)
    print(f"SAM ({prompt_type}): Dice {df.dice.mean():.4f} ± {df.dice.std():.4f} | "
          f"IoU {df.iou.mean():.4f} | {df.time_ms.mean():.1f} ms/img")
    return df


def run_medsam(images, masks, test_names, prompts, results_dir='results'):
    """Run MedSAM baseline"""
    if not SAM_AVAILABLE or not prompts:
        print("Warning: MedSAM not available or no prompts, skipping")
        return None
    
    predictor = load_sam_predictor(model_path='models/medsam_vit_b.pth')
    if not predictor:
        return None
    
    print("Running MedSAM ViT-B with box prompts...")
    preds, times = [], []
    
    for name in tqdm(test_names, desc="MedSAM"):
        if name not in prompts:
            continue
        
        t0 = time.perf_counter()
        img = images[name].astype(np.uint8) if images[name].dtype != np.uint8 else images[name]
        predictor.set_image(img)
        
        x0, y0, x1, y1 = prompts[name]['box']
        masks_medsam, _, _ = predictor.predict(box=np.array([x0, y0, x1, y1]), multimask_output=False)
        preds.append(masks_medsam[0])
        times.append(time.perf_counter() - t0)
    
    df = save_results('medsam_box', test_names, preds, times, masks, results_dir)
    print(f"MedSAM (box): Dice {df.dice.mean():.4f} ± {df.dice.std():.4f} | "
          f"IoU {df.iou.mean():.4f} | {df.time_ms.mean():.1f} ms/img")
    return df


def main():
    parser = argparse.ArgumentParser(description="Run baseline segmentation methods")
    parser.add_argument(
        "--methods", nargs="+",
        choices=["otsu", "grabcut", "sam", "sam_1pt", "sam_3pt", "medsam"],
        default=["otsu", "grabcut", "sam"],
        help="Methods to run"
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Limit test samples")
    parser.add_argument("--skip-prompts", action="store_true", help="Skip creating prompts")
    
    args = parser.parse_args()
    
    print("Loading data...")
    images, masks, filenames = load_preprocessed()
    if images is None:
        print("Error: No preprocessed data found.")
        print("Run: python data_preprocess.py --save")
        return 1
    
    split = load_split()
    test_names = split['test'][:args.max_samples] if args.max_samples else split['test']
    print(f"Loaded {len(images)} images, using {len(test_names)} test samples")
    
    # Create prompts
    prompts = None
    if not args.skip_prompts and any(m in args.methods for m in ['grabcut', 'sam', 'sam_1pt', 'sam_3pt', 'medsam']):
        print("\nCreating prompts for GrabCut/SAM/MedSAM...")
        from scipy.ndimage import distance_transform_edt
        
        prompts = {}
        rng = np.random.RandomState(123)
        
        for name in tqdm(split['val'] + split['test'], desc="Creating prompts"):
            mask = masks[name]
            ys, xs = np.where(mask)
            
            if len(xs) == 0:
                prompts[name] = {'box': [0, 0, 1, 1], 'points_1': [[176, 176]], 'points_3': [[176, 176]]*3}
                continue
            
            # Bounding box with padding
            x0, x1 = xs.min(), xs.max()
            y0, y1 = ys.min(), ys.max()
            w, h = x1 - x0 + 1, y1 - y0 + 1
            pad = rng.uniform(0.05, 0.10, size=4)
            box = [
                int(max(0, round(x0 - pad[0] * w))),
                int(max(0, round(y0 - pad[1] * h))),
                int(min(351, round(x1 + pad[2] * w))),
                int(min(351, round(y1 + pad[3] * h)))
            ]
            
            # Center point (distance transform)
            dt = distance_transform_edt(mask)
            y, x = np.unravel_index(dt.argmax(), dt.shape)
            points_1 = [[int(x), int(y)]]
            
            # 3 random points
            pts_y, pts_x = np.where(mask)
            indices = rng.choice(len(pts_x), size=min(3, len(pts_x)), replace=False)
            points_3 = [[int(pts_x[i]), int(pts_y[i])] for i in indices]
            
            prompts[name] = {'box': box, 'points_1': points_1, 'points_3': points_3}
        
        with open('results/prompts.json', 'w') as f:
            json.dump(prompts, f)
        print(f"Saved prompts for {len(prompts)} images")
    
    # Run selected methods
    print(f"\nRunning baselines: {', '.join(args.methods)}")
    for method in args.methods:
        run_method(method, images, masks, test_names, prompts)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""
    Example commands:

    Run baselines with default methods
        python run_baselines.py --methods  

    Run baselines with specific methods and max samples
        python run_baselines.py --methods grabcut sam sam_1pt sam_3pt medsam --max-samples 100

"""