import os
import torch
import numpy as np
from PIL import Image
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util import util
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

"""
This script performs a quantitative evaluation of a trained pix2pix model 
using the CloudDataset validation split. 

Metrics:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)

Usage:
    python evaluate.py --dataroot . --name cloud_baseline --model pix2pix --dataset_mode cloud
"""

if __name__ == "__main__":
    # Load options
    opt = TestOptions().parse()
    opt.device = util.init_ddp()
    
    # Force specific parameters for standard evaluation
    opt.num_threads = 0   # test code only supports num_threads = 0
    opt.batch_size = 1    # evaluation is done per image
    opt.serial_batches = True  # no shuffle
    opt.no_flip = True    # no flip
    opt.display_id = -1   # no visdom
    opt.phase = 'val'     # evaluate on validation set
    
    # Initialize dataset and model
    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    psnr_scores = []
    ssim_scores = []

    print(f"Starting evaluation on phase '{opt.phase}' ({len(dataset)} samples)...")

    for i, data in enumerate(dataset):
        # Forward pass
        model.set_input(data)
        with torch.no_grad():
            model.test()
            
        visuals = model.get_current_visuals()
        
        # Convert tensors to [0, 255] numpy images
        # real_B is the target (clear optical), fake_B is the reconstruction
        gt_img = util.tensor2im(visuals['real_B'])
        pred_img = util.tensor2im(visuals['fake_B'])
        
        # Compute metrics
        # data_range=255 because util.tensor2im returns uint8 [0, 255]
        p_val = psnr(gt_img, pred_img, data_range=255)
        s_val = ssim(gt_img, pred_img, data_range=255, channel_axis=-1)
        
        psnr_scores.append(p_val)
        ssim_scores.append(s_val)

        if (i + 1) % 50 == 0:
            avg_p = np.mean(psnr_scores)
            avg_s = np.mean(ssim_scores)
            print(f"Progress: {i+1}/{len(dataset)} | Running Avg PSNR: {avg_p:.2f} | Running Avg SSIM: {avg_s:.4f}")

    # Final Statistics
    mean_psnr = np.mean(psnr_scores)
    std_psnr = np.std(psnr_scores)
    mean_ssim = np.mean(ssim_scores)
    std_ssim = np.std(ssim_scores)

    print("\n" + "="*40)
    print("      FINAL EVALUATION RESULTS")
    print("="*40)
    print(f"Model ID:   {opt.name}")
    print(f"Epoch:      {opt.epoch}")
    print(f"Samples:    {len(psnr_scores)}")
    print("-"*40)
    print(f"Mean PSNR:  {mean_psnr:.4f} \u00b1 {std_psnr:.4f}")
    print(f"Mean SSIM:  {mean_ssim:.4f} \u00b1 {std_ssim:.4f}")
    print("="*40)

    # Save results to a text file in the checkpoint directory
    result_path = os.path.join(opt.checkpoints_dir, opt.name, f"eval_results_{opt.epoch}.txt")
    with open(result_path, 'w') as f:
        f.write(f"Evaluation Results for {opt.name} - Epoch {opt.epoch}\n")
        f.write(f"PSNR: {mean_psnr:.4f} +/- {std_psnr:.4f}\n")
        f.write(f"SSIM: {mean_ssim:.4f} +/- {std_ssim:.4f}\n")
    
    print(f"Results saved to: {result_path}")
