import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Add the pytorch-CycleGAN-and-pix2pix directory to sys.path
repo_path = os.path.abspath('pytorch-CycleGAN-and-pix2pix')
sys.path.append(repo_path)

from options.train_options import TrainOptions
from data import create_dataset

def verify():
    # Verify Train Phase
    print("\n--- Verifying TRAIN Phase ---")
    
    base_args = [
        'verify_dataset.py',
        '--dataroot', '.',
        '--dataset_mode', 'cloud',
        '--model', 'pix2pix',
        '--name', 'test_cloud_dataset',
        '--no_flip',
        '--batch_size', '1',
        '--max_dataset_size', '10',
        '--preprocess', 'none'
    ]
    
    sys.argv = base_args + ['--phase', 'train']
    opt_train = TrainOptions().parse()
    dataset_train = create_dataset(opt_train)
    print(f"Train Dataset Size: {len(dataset_train)}")
    
    # Verify Val Phase
    print("\n--- Verifying VAL Phase ---")
    sys.argv = base_args + ['--phase', 'val']
    opt_val = TrainOptions().parse()
    dataset_val = create_dataset(opt_val)
    print(f"Val Dataset Size: {len(dataset_val)}")

    # Sanity check: Ensure they are distinct
    train_paths = set(dataset_train.dataset.opt_paths)
    val_paths = set(dataset_val.dataset.opt_paths)
    intersection = train_paths.intersection(val_paths)
    print(f"Intersection size: {len(intersection)} (Expect 0)")

    if len(intersection) == 0 and len(dataset_train) > 0 and len(dataset_val) > 0:
        print("\nSUCCESS: Automatic 80/20 split is working correctly!")
        
        # Visualize one sample from train
        data = next(iter(dataset_train))
        A = data['A'] # (1, 4, 256, 256)
        B = data['B'] # (1, 3, 256, 256)
        
        A_np = A[0].numpy()
        B_np = B[0].numpy()
        
        cloudy_rgb = np.transpose((A_np[:3] + 1) / 2, (1, 2, 0))
        sar = (A_np[3] + 1) / 2
        clear_rgb = np.transpose((B_np + 1) / 2, (1, 2, 0))
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(np.clip(cloudy_rgb, 0, 1))
        axes[0].set_title('Input: Cloudy Optical (RGB)')
        axes[0].axis('off')
        
        axes[1].imshow(np.clip(sar, 0, 1), cmap='gray')
        axes[1].set_title('Input: SAR (1ch)')
        axes[1].axis('off')
        
        axes[2].imshow(np.clip(clear_rgb, 0, 1))
        axes[2].set_title('Target: Clear Optical (RGB)')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig('dataset_verification.png')
        print("Verification image saved as 'dataset_verification.png'.")
    else:
        print("\nFAILURE: Split logic issue.")

if __name__ == '__main__':
    verify()
