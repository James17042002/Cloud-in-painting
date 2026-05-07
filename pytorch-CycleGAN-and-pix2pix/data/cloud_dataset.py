import os
import random
import numpy as np
import torch
from data.base_dataset import BaseDataset, get_params, get_transform
from data.image_folder import make_dataset
from PIL import Image

class CloudDataset(BaseDataset):
    """A dataset class for Cloud In-painting task.
    
    It constructs training pairs by taking clear optical and SAR images from QXSLAB_SAROPT,
    randomly sampling a cloud texture from the 'clouds' directory, blending them using
    synthetic alpha blending, and concatenating the resulting cloudy RGB and SAR images
    to form a 4-channel input (A). The original clear RGB image serves as the target (B).
    
    Directory structure expected under dataroot:
    - QXSLAB_SAROPT/opt_256_oc_0.2/ (Clean Optical images)
    - QXSLAB_SAROPT/sar_256_oc_0.2/ (SAR images)
    - clouds/ (Synthetically extracted cloud patches)
    """

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new dataset-specific options, and rewrite default values for existing options."""
        parser.set_defaults(input_nc=4, output_nc=3, dataset_mode='cloud')
        parser.add_argument('--min_cloud_cov', type=float, default=0.0, help='Minimum cloud coverage (0.0 to 1.0)')
        parser.add_argument('--max_cloud_cov', type=float, default=1.0, help='Maximum cloud coverage (0.0 to 1.0)')
        return parser

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        # Define paths relative to the dataroot (self.root)
        self.dir_opt = os.path.join(self.root, 'QXSLAB_SAROPT', 'opt_256_oc_0.2')
        self.dir_sar = os.path.join(self.root, 'QXSLAB_SAROPT', 'sar_256_oc_0.2')
        self.dir_clouds = os.path.join(self.root, 'clouds')

        # Load image paths
        opt_paths_all = sorted(make_dataset(self.dir_opt, opt.max_dataset_size))
        sar_paths_all = sorted(make_dataset(self.dir_sar, opt.max_dataset_size))
        self.cloud_paths = sorted(make_dataset(self.dir_clouds, float('inf'))) # Use all clouds

        # Data consistency check
        if len(opt_paths_all) != len(sar_paths_all):
            raise ValueError(f"Mismatch in number of optical ({len(opt_paths_all)}) and SAR ({len(sar_paths_all)}) images.")
        
        if len(self.cloud_paths) == 0:
            raise ValueError("No cloud patches found in 'clouds/' directory. Please run extraction first.")

        # Automatic 80/20 Split Logic
        # Shuffling with a fixed seed ensuring that the 'train' and 'val' calls see the same permutation
        indices = list(range(len(opt_paths_all)))
        random.Random(42).shuffle(indices)
        
        split_idx = int(len(indices) * 0.8)
        
        if self.opt.phase == 'train':
            target_indices = indices[:split_idx]
        else: # 'val' or 'test'
            target_indices = indices[split_idx:]
            
        self.opt_paths = [opt_paths_all[i] for i in target_indices]
        self.sar_paths = [sar_paths_all[i] for i in target_indices]
        
        print(f"CloudDataset - Phase: {self.opt.phase} | Samples: {len(self.opt_paths)}")

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor) - - 4-channel input (Concatenated Cloudy RGB + SAR)
            B (tensor) - - 3-channel target (Clean RGB)
        """
        # 1. Load clean optical and grayscale SAR
        opt_path = self.opt_paths[index]
        sar_path = self.sar_paths[index]
        
        clean_opt_pil = Image.open(opt_path).convert('RGB')
        sar_pil = Image.open(sar_path).convert('L') # 1 channel
        
        # 2. Pick a random cloud patch within coverage limits
        max_tries = 100
        for _ in range(max_tries):
            cloud_path = random.choice(self.cloud_paths)
            cloud_pil = Image.open(cloud_path).convert('RGB')
            cloud_np = np.array(cloud_pil).astype(np.float32)
            
            # Extract binary mask M from the cloud texture patch (non-zero pixels)
            mask = (np.mean(cloud_np, axis=2, keepdims=True) > 1.0).astype(np.float32)
            coverage = np.mean(mask)
            
            if getattr(self.opt, 'min_cloud_cov', 0.0) <= coverage <= getattr(self.opt, 'max_cloud_cov', 1.0):
                break
        
        # 3. Synthetic Cloud Blending Logic
        # I_cloudy = (1 - alpha * M) * I_clear + (alpha * M) * C
        alpha = random.uniform(0.5, 0.95)
        
        clean_np = np.array(clean_opt_pil).astype(np.float32)
        
        # Apply alpha blending
        cloudy_np = (1.0 - alpha * mask) * clean_np + (alpha * mask) * cloud_np
        cloudy_np = np.clip(cloudy_np, 0, 255).astype(np.uint8)
        cloudy_pil = Image.fromarray(cloudy_np)
        
        # 4. Transformations
        # Generate shared geometric parameters for consistent flipping/cropping
        transform_params = get_params(self.opt, clean_opt_pil.size)
        
        # Define transforms
        # tf_rgb normalizes to [-1, 1] with 3 channels
        # tf_gray normalizes to [-1, 1] with 1 channel
        tf_rgb = get_transform(self.opt, transform_params, grayscale=False)
        tf_gray = get_transform(self.opt, transform_params, grayscale=True)
        
        # Apply transforms
        cloudy_rgb_tensor = tf_rgb(cloudy_pil) # 3 ch
        clean_rgb_tensor = tf_rgb(clean_opt_pil) # 3 ch (target)
        sar_tensor = tf_gray(sar_pil) # 1 ch
        
        # 5. Concatenation (RGB + SAR = 4 channels)
        input_A = torch.cat([cloudy_rgb_tensor, sar_tensor], dim=0)
        
        return {
            'A': input_A,
            'B': clean_rgb_tensor,
            'A_paths': opt_path,
            'B_paths': opt_path
        }

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.opt_paths)
