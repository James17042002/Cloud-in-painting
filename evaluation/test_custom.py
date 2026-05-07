import os
import sys
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Add the pix2pix directory to sys.path
sys.path.append(os.path.join(os.getcwd(), 'pytorch-CycleGAN-and-pix2pix'))

from options.test_options import TestOptions
from models import create_model
from util import util

def center_crop_and_resize(img, size=256):
    w, h = img.size
    min_dim = min(w, h)
    left = (w - min_dim) / 2
    top = (h - min_dim) / 2
    right = (w + min_dim) / 2
    bottom = (h + min_dim) / 2
    img_cropped = img.crop((left, top, right, bottom))
    return img_cropped.resize((size, size), Image.BICUBIC)

def main():
    # Setup options
    opt = TestOptions().parse()
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True
    opt.display_id = -1
    opt.device = util.init_ddp()

    # Create model
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    # Load Images
    cloudy_path = 'Test/Cloudy_Image.png'
    sar_path = 'Test/Sar_image.png'
    clear_path = 'Test/Clear_image.png'

    if not all([os.path.exists(p) for p in [cloudy_path, sar_path, clear_path]]):
        print(f"Error: One or more images missing in 'Test/' folder.")
        return

    cloudy_pil = Image.open(cloudy_path).convert('RGB')
    sar_pil = Image.open(sar_path).convert('L')
    clear_pil = Image.open(clear_path).convert('RGB')

    # Preprocessing: Square Crop then Resize to 256
    cloudy_pil = center_crop_and_resize(cloudy_pil)
    sar_pil = center_crop_and_resize(sar_pil)
    clear_pil = center_crop_and_resize(clear_pil)

    # Tensor Conversion (Normalize to [-1, 1])
    transform_rgb = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    transform_gray = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    cloudy_tensor = transform_rgb(cloudy_pil).unsqueeze(0).to(opt.device)
    sar_tensor = transform_gray(sar_pil).unsqueeze(0).to(opt.device)
    clear_tensor = transform_rgb(clear_pil).unsqueeze(0).to(opt.device)

    # Concatenate Cloudy (3-ch) and SAR (1-ch)
    input_A = torch.cat([cloudy_tensor, sar_tensor], dim=1)

    # Inference
    with torch.no_grad():
        # netG expects 4 channels
        fake_B = model.netG(input_A)

    # Convert back to images for metrics and display
    pred_img = util.tensor2im(fake_B)
    gt_img = util.tensor2im(clear_tensor)
    cloudy_disp = util.tensor2im(cloudy_tensor)
    sar_disp = util.tensor2im(sar_tensor)

    # Calculate metrics
    psnr_val = psnr(gt_img, pred_img, data_range=255)
    ssim_val = ssim(gt_img, pred_img, data_range=255, channel_axis=-1)

    print(f"\n========================================")
    print(f"      CUSTOM TEST RESULTS (CROP+RESIZE)")
    print(f"========================================")
    print(f"PSNR: {psnr_val:.4f}")
    print(f"SSIM: {ssim_val:.4f}")
    print(f"========================================\n")

    # Create montage (1x4 grid)
    h, w, _ = pred_img.shape
    montage = np.zeros((h, w * 4, 3), dtype=np.uint8)
    montage[:, 0:w, :] = cloudy_disp
    montage[:, w:2*w, :] = sar_disp
    montage[:, 2*w:3*w, :] = pred_img
    montage[:, 3*w:4*w, :] = gt_img

    result_img = Image.fromarray(montage)
    save_path = 'Test/comparison_result.png'
    result_img.save(save_path)
    print(f"Montage saved to: {save_path}")
    print("Columns: [Cloudy] | [SAR] | [Prediction] | [Ground Truth]")

if __name__ == "__main__":
    main()
