import os
import sys
import random
import torch
import numpy as np
from PIL import Image

# Add the pix2pix directory to sys.path
sys.path.append(os.path.join(os.getcwd(), 'pytorch-CycleGAN-and-pix2pix'))

from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util import util

def main():
    # Setup options
    opt = TestOptions().parse()
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = False # Random sample
    opt.no_flip = True
    opt.display_id = -1
    opt.phase = 'val'
    opt.device = util.init_ddp()

    # Initialize dataset and model
    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    # Create samples directory
    samples_dir = os.path.join(opt.checkpoints_dir, opt.name, 'samples')
    os.makedirs(samples_dir, exist_ok=True)

    print(f"Generating 10 samples in {samples_dir}...")

    # Get random indices to avoid just taking the first 10
    total_samples = len(dataset)
    indices = random.sample(range(total_samples), 10)

    for i, idx in enumerate(indices):
        data = dataset.dataset[idx]
        # Dataset returns a dict, we need to add a batch dimension for the model
        data['A'] = data['A'].unsqueeze(0)
        data['B'] = data['B'].unsqueeze(0)
        
        model.set_input(data)
        
        with torch.no_grad():
            model.test()
            
        visuals = model.get_current_visuals()
        
        # real_A is (1, 4, 256, 256)
        real_A = visuals['real_A']
        cloudy_tensor = real_A[:, :3, :, :]
        sar_tensor = real_A[:, 3:, :, :]
        
        # Convert to images
        cloudy_img = util.tensor2im(cloudy_tensor)
        sar_img = util.tensor2im(sar_tensor)
        pred_img = util.tensor2im(visuals['fake_B'])
        gt_img = util.tensor2im(visuals['real_B'])
        
        # Create montage (1x4 grid)
        h, w, _ = cloudy_img.shape
        montage = np.zeros((h, w * 4, 3), dtype=np.uint8)
        montage[:, 0:w, :] = cloudy_img
        montage[:, w:2*w, :] = sar_img
        montage[:, 2*w:3*w, :] = pred_img
        montage[:, 3*w:4*w, :] = gt_img
        
        result_img = Image.fromarray(montage)
        save_path = os.path.join(samples_dir, f'sample_{i+1:02d}.png')
        result_img.save(save_path)
        print(f"Saved {save_path}")

    print(f"\nFinished generating 10 samples.")
    print("Columns: [Cloudy Input] | [SAR Input] | [Model Prediction] | [Ground Truth]")

if __name__ == "__main__":
    main()
