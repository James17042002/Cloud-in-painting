import os
import sys
import random
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Add the pix2pix directory to sys.path
sys.path.append(os.path.join(os.getcwd(), 'pytorch-CycleGAN-and-pix2pix'))

from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util import util

def compute_metrics(real_B, fake_B):
    # PSNR Computation
    gt_img = util.tensor2im(real_B).astype(np.float64)
    pred_img = util.tensor2im(fake_B).astype(np.float64)
    
    mse = np.mean((gt_img - pred_img) ** 2)
    if mse == 0:
        psnr_val = 100.0
    else:
        psnr_val = 10 * np.log10((255.0 ** 2) / mse)
        
    # SSIM Computation using PyTorch F.conv2d
    img1 = (real_B.detach() + 1.0) / 2.0
    img2 = (fake_B.detach() + 1.0) / 2.0
    
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    window = torch.ones((1, 1, 11, 11), device=img1.device) / 121.0
    window = window.expand(3, 1, 11, 11)
    
    mu1 = F.conv2d(img1, window, padding=5, groups=3)
    mu2 = F.conv2d(img2, window, padding=5, groups=3)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(img1 * img1, window, padding=5, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=5, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=5, groups=3) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim_val = ssim_map.mean().item()
    
    return psnr_val, ssim_val

def save_montage(data, visuals, save_path):
    # Extract original Cloudy and SAR from the 4-channel input A
    cloudy_tensor = data['A'][:, :3, :, :].cpu()
    sar_tensor = data['A'][:, 3:, :, :].cpu()
    
    cloudy_img = util.tensor2im(cloudy_tensor)
    sar_img = util.tensor2im(sar_tensor)
    
    pred_img = util.tensor2im(visuals['fake_B'])
    gt_img = util.tensor2im(visuals['real_B'])
    
    h, w, _ = cloudy_img.shape
    montage = np.zeros((h, w * 4, 3), dtype=np.uint8)
    montage[:, 0:w, :] = cloudy_img
    montage[:, w:2*w, :] = sar_img
    montage[:, 2*w:3*w, :] = pred_img
    montage[:, 3*w:4*w, :] = gt_img
    
    Image.fromarray(montage).save(save_path)

def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluation.py <PATH_TO_TEST_FOLDER>")
        sys.exit(1)
        
    test_folder = sys.argv[1]

    N = 25
    bins = [(0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8)]
    midpoints = [25, 35, 45, 55, 65, 75]
    variants = ['Optical_only', 'SAR_only', 'Optical_SAR']

    results = {v: {'psnr': [[], [], [], [], [], []], 'ssim': [[], [], [], [], [], []]} for v in variants}

    sys.argv = [
        'test.py', 
        '--name', 'cloud_baseline', 
        '--dataset_mode', 'cloud', 
        '--dataroot', test_folder,
        '--model', 'pix2pix'
    ]

    opt = TestOptions().parse()
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = False 
    opt.no_flip = True
    opt.display_id = -1
    opt.phase = 'val'
    opt.device = util.init_ddp()

    model = create_model(opt)
    model.setup(opt)
    model.eval()
    print('Model loaded successfully!')

    samples_dir = 'evaluation_samples'
    os.makedirs(samples_dir, exist_ok=True)

    for bin_idx, (min_cov, max_cov) in enumerate(bins):
        bin_name = f"{int(min_cov*100)}_{int(max_cov*100)}"
        print(f"\n--- Processing Bin: {bin_name}% ---")
        
        bin_dir = os.path.join(samples_dir, f'bin_{bin_name}')
        os.makedirs(bin_dir, exist_ok=True)
        
        opt.min_cloud_cov = min_cov
        opt.max_cloud_cov = max_cov
        dataset = create_dataset(opt)
        
        total_samples = len(dataset)
        indices = random.sample(range(total_samples), N)
        
        for i, idx in enumerate(indices):
            if (i+1) % 5 == 0:
                print(f"Sample {i+1}/{N}")
            
            raw_data = dataset.dataset[idx]
            
            for var in variants:
                data = {
                    'A': raw_data['A'].unsqueeze(0).clone(),
                    'B': raw_data['B'].unsqueeze(0).clone(),
                    'A_paths': raw_data['A_paths'],
                    'B_paths': raw_data['B_paths']
                }
                
                # Input Manipulation for Ablation Study
                if var == 'Optical_only':
                    data['A'][:, 3:, :, :] = -1.0 # Zero out SAR channel
                elif var == 'SAR_only':
                    data['A'][:, :3, :, :] = -1.0 # Zero out Optical channels
                    
                model.set_input(data)
                with torch.no_grad():
                    model.test()
                    
                visuals = model.get_current_visuals()
                p, s = compute_metrics(visuals['real_B'], visuals['fake_B'])
                
                results[var]['psnr'][bin_idx].append(p)
                results[var]['ssim'][bin_idx].append(s)
                
                # Save the first 20 samples for the baseline model
                if var == 'Optical_SAR' and i < 20:
                    save_path = os.path.join(bin_dir, f'sample_{i+1:02d}.png')
                    save_montage(data, visuals, save_path)
                
    print("\nEvaluation complete! Generating plots...")

    # Generate Plots with Error Bars
    for metric in ['psnr', 'ssim']:
        plt.figure(figsize=(10, 6))
        
        for var in variants:
            means = []
            stds = []
            
            for bin_idx in range(len(bins)):
                vals = results[var][metric][bin_idx]
                means.append(np.mean(vals))
                stds.append(np.std(vals))
                
            label = 'Optical + SAR' if var == 'Optical_SAR' else var.replace('_', ' ')
            
            # Plot curve with mean and standard deviation
            plt.errorbar(midpoints, means, yerr=stds, marker='o', capsize=5, label=label, linewidth=2)
            print(f"[{metric.upper()}] {label}: Means={np.round(means, 2)}, Stds={np.round(stds, 2)}")
            
        plt.xlabel('Cloudiness Level (%)')
        plt.ylabel(metric.upper())
        plt.title(f'Mean and Standard Deviation of {metric.upper()} vs Cloudiness Level')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(midpoints, [f"{m}%" for m in midpoints])
        
        out_path = f'{metric}_vs_cloudiness.png'
        plt.savefig(out_path)
        print(f"Saved plot: {out_path}\n")

if __name__ == "__main__":
    main()
